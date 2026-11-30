import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# Adapted from BIT_CD in:
# https://github.com/justchenhao/BIT_CD/blob/master/models/networks.py
# https://github.com/justchenhao/BIT_CD/blob/master/models/help_funcs.py
#
# Local alignment notes:
# - Uses a ResNet18 backbone initialized from scratch with a 6-channel first
#   convolution for HLS endpoints.
# - Returns raw 2-class logits for this codebase's CE/Dice training.


class TwoLayerConv2d(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__(
            nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size,
                      padding=kernel_size // 2, stride=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                      padding=kernel_size // 2, stride=1),
        )


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim ** -0.5
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        b, n, _ = x.shape
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = [
            t.reshape(b, n, self.heads, -1).transpose(1, 2)
            for t in qkv
        ]
        dots = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        attn = dots.softmax(dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class CrossAttention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.scale = dim ** -0.5
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def forward(self, x, memory):
        b, n, _ = x.shape
        m = memory.shape[1]
        q = self.to_q(x).reshape(b, n, self.heads, -1).transpose(1, 2)
        k = self.to_k(memory).reshape(b, m, self.heads, -1).transpose(1, 2)
        v = self.to_v(memory).reshape(b, m, self.heads, -1).transpose(1, 2)
        dots = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        attn = dots.softmax(dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = out.transpose(1, 2).reshape(b, n, -1)
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth=1, heads=8, dim_head=64, mlp_dim=64, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(dim),
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                nn.LayerNorm(dim),
                FeedForward(dim, mlp_dim, dropout=dropout),
            ])
            for _ in range(depth)
        ])

    def forward(self, x):
        for norm1, attn, norm2, ff in self.layers:
            x = attn(norm1(x)) + x
            x = ff(norm2(x)) + x
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, dim, depth=1, heads=8, dim_head=64, mlp_dim=64, dropout=0.0):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleList([
                nn.LayerNorm(dim),
                CrossAttention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                nn.LayerNorm(dim),
                FeedForward(dim, mlp_dim, dropout=dropout),
            ])
            for _ in range(depth)
        ])

    def forward(self, x, memory):
        for norm1, attn, norm2, ff in self.layers:
            x = attn(norm1(x), memory) + x
            x = ff(norm2(x)) + x
        return x


def resnet18_hls(in_channels):
    resnet = models.resnet18(weights=None)
    resnet.conv1 = nn.Conv2d(
        in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    return resnet


class BITChangeDetector(nn.Module):
    def __init__(
        self,
        in_channels=6,
        n_classes=2,
        token_len=4,
        enc_depth=1,
        dec_depth=1,
        dim_head=64,
        decoder_dim_head=64,
        with_pos="learned",
    ):
        super().__init__()
        self.resnet = resnet18_hls(in_channels)
        self.token_len = token_len
        self.with_pos = with_pos
        self.upsamplex2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.upsamplex4 = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False)
        self.conv_pred = nn.Conv2d(128, 32, kernel_size=3, padding=1)
        self.classifier = TwoLayerConv2d(in_channels=32, out_channels=n_classes)
        self.conv_a = nn.Conv2d(32, token_len, kernel_size=1, padding=0, bias=False)
        if with_pos == "learned":
            self.pos_embedding = nn.Parameter(torch.randn(1, token_len * 2, 32))
        self.transformer = Transformer(
            dim=32, depth=enc_depth, heads=8, dim_head=dim_head, mlp_dim=64, dropout=0.0
        )
        self.transformer_decoder = TransformerDecoder(
            dim=32, depth=dec_depth, heads=8, dim_head=decoder_dim_head, mlp_dim=64, dropout=0.0
        )

    def forward_single(self, x):
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)
        x = self.resnet.layer1(x)
        x = self.resnet.layer2(x)
        x = self.upsamplex2(x)
        return self.conv_pred(x)

    def semantic_tokens(self, x):
        b, c, _, _ = x.shape
        attention = self.conv_a(x).view(b, self.token_len, -1).contiguous()
        attention = torch.softmax(attention, dim=-1)
        x_flat = x.view(b, c, -1).contiguous()
        return torch.einsum("bln,bcn->blc", attention, x_flat)

    def decode_tokens(self, x, memory):
        b, c, h, w = x.shape
        x_tokens = x.flatten(2).transpose(1, 2)
        x_tokens = self.transformer_decoder(x_tokens, memory)
        return x_tokens.transpose(1, 2).reshape(b, c, h, w)

    def forward(self, x1, x2):
        x1 = self.forward_single(x1)
        x2 = self.forward_single(x2)
        token1 = self.semantic_tokens(x1)
        token2 = self.semantic_tokens(x2)
        tokens = torch.cat([token1, token2], dim=1)
        if self.with_pos == "learned":
            tokens = tokens + self.pos_embedding
        token1, token2 = self.transformer(tokens).chunk(2, dim=1)
        x1 = self.decode_tokens(x1, token1)
        x2 = self.decode_tokens(x2, token2)
        x = torch.abs(x1 - x2)
        x = self.upsamplex4(x)
        return self.classifier(x)
