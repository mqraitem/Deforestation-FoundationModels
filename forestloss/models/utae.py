"""U-TAE architecture adapted from the official utae-paps implementation.

Reference implementation:
https://github.com/VSainteuf/utae-paps

This file keeps the original U-TAE design choices where they matter for model
behavior: strided temporal-shared 2D encoder blocks, LTAE2d, grouped attention
skip aggregation, and the official default widths/heads. The repo-facing
interface remains (B, C, T, H, W) -> logits (B, n_classes, H, W).
"""

import copy
import math

import torch
import torch.nn as nn


class PositionalEncoder(nn.Module):
    def __init__(self, d, T=1000, repeat=None):
        super().__init__()
        self.d = d
        self.T = T
        self.repeat = repeat

    def forward(self, batch_positions):
        # batch_positions: (N, T)
        device = batch_positions.device
        div_term = torch.exp(
            torch.arange(0, self.d, 2, device=device, dtype=torch.float32)
            * -(math.log(self.T) / self.d)
        )
        pe = torch.zeros(*batch_positions.shape, self.d, device=device)
        positions = batch_positions.float().unsqueeze(-1)
        pe[..., 0::2] = torch.sin(positions * div_term)
        pe[..., 1::2] = torch.cos(positions * div_term[: pe[..., 1::2].shape[-1]])
        if self.repeat is not None:
            pe = pe.repeat_interleave(self.repeat, dim=-1)
        return pe


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, q, k, v, pad_mask=None):
        attn = torch.matmul(q.unsqueeze(1), k.transpose(1, 2)) / self.temperature
        if pad_mask is not None:
            attn = attn.masked_fill(pad_mask.unsqueeze(1), -1e3)
        attn = self.dropout(self.softmax(attn))
        output = torch.matmul(attn, v)
        return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head, d_k, d_in):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_k
        self.d_in = d_in
        self.Q = nn.Parameter(torch.zeros((n_head, d_k))).requires_grad_(True)
        nn.init.normal_(self.Q, mean=0, std=math.sqrt(2.0 / d_k))
        self.fc1_k = nn.Linear(d_in, n_head * d_k)
        nn.init.normal_(self.fc1_k.weight, mean=0, std=math.sqrt(2.0 / d_k))
        self.attention = ScaledDotProductAttention(temperature=math.sqrt(d_k))

    def forward(self, v, pad_mask=None):
        d_k, d_in, n_head = self.d_k, self.d_in, self.n_head
        sz_b, seq_len, _ = v.size()
        q = torch.stack([self.Q for _ in range(sz_b)], dim=1).view(-1, d_k)
        k = self.fc1_k(v).view(sz_b, seq_len, n_head, d_k)
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, seq_len, d_k)
        if pad_mask is not None:
            pad_mask = pad_mask.repeat((n_head, 1))
        value = torch.stack(v.split(v.shape[-1] // n_head, dim=-1)).view(
            n_head * sz_b, seq_len, -1
        )
        output, attn = self.attention(q, k, value, pad_mask=pad_mask)
        attn = attn.view(n_head, sz_b, seq_len)
        output = output.view(n_head, sz_b, d_in // n_head)
        return output, attn


class LTAE2d(nn.Module):
    """Official-style Lightweight Temporal Attention Encoder."""

    def __init__(
        self,
        in_channels=128,
        n_head=16,
        d_k=4,
        mlp=(256, 128),
        dropout=0.2,
        d_model=256,
        T=1000,
        return_att=False,
        positional_encoding=True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.mlp = list(copy.deepcopy(mlp))
        self.return_att = return_att
        self.n_head = n_head
        if d_model is not None:
            self.d_model = d_model
            self.inconv = nn.Conv1d(in_channels, d_model, 1)
        else:
            self.d_model = in_channels
            self.inconv = None
        if self.mlp[0] != self.d_model:
            raise ValueError("First MLP width must match d_model")
        if positional_encoding:
            self.positional_encoder = PositionalEncoder(
                self.d_model // n_head, T=T, repeat=n_head
            )
        else:
            self.positional_encoder = None
        self.attention_heads = MultiHeadAttention(
            n_head=n_head, d_k=d_k, d_in=self.d_model
        )
        self.in_norm = nn.GroupNorm(num_groups=n_head, num_channels=self.in_channels)
        self.out_norm = nn.GroupNorm(num_groups=n_head, num_channels=self.mlp[-1])

        layers = []
        for i in range(len(self.mlp) - 1):
            layers.extend([
                nn.Linear(self.mlp[i], self.mlp[i + 1]),
                nn.BatchNorm1d(self.mlp[i + 1]),
                nn.ReLU(),
            ])
        self.mlp = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, batch_positions=None, pad_mask=None):
        sz_b, seq_len, d, h, w = x.shape
        if pad_mask is not None:
            pad_mask = (
                pad_mask.unsqueeze(-1)
                .repeat((1, 1, h))
                .unsqueeze(-1)
                .repeat((1, 1, 1, w))
            )
            pad_mask = pad_mask.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)

        out = x.permute(0, 3, 4, 1, 2).contiguous().view(sz_b * h * w, seq_len, d)
        out = self.in_norm(out.permute(0, 2, 1)).permute(0, 2, 1)
        if self.inconv is not None:
            out = self.inconv(out.permute(0, 2, 1)).permute(0, 2, 1)
        if self.positional_encoder is not None:
            if batch_positions is None:
                batch_positions = torch.arange(seq_len, device=x.device).unsqueeze(0).repeat(sz_b, 1)
            bp = (
                batch_positions.unsqueeze(-1)
                .repeat((1, 1, h))
                .unsqueeze(-1)
                .repeat((1, 1, 1, w))
            )
            bp = bp.permute(0, 2, 3, 1).contiguous().view(sz_b * h * w, seq_len)
            out = out + self.positional_encoder(bp)

        out, attn = self.attention_heads(out, pad_mask=pad_mask)
        out = out.permute(1, 0, 2).contiguous().view(sz_b * h * w, -1)
        out = self.dropout(self.mlp(out))
        out = self.out_norm(out) if self.out_norm is not None else out
        out = out.view(sz_b, h, w, -1).permute(0, 3, 1, 2)
        attn = attn.view(self.n_head, sz_b, h, w, seq_len).permute(0, 1, 4, 2, 3)
        if self.return_att:
            return out, attn
        return out


class TemporallySharedBlock(nn.Module):
    def __init__(self, pad_value=None):
        super().__init__()
        self.out_shape = None
        self.pad_value = pad_value

    def smart_forward(self, input):
        if len(input.shape) == 4:
            return self.forward(input)
        b, t, c, h, w = input.shape
        out = input.view(b * t, c, h, w)
        if self.pad_value is not None:
            pad_mask = (out == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)
            if pad_mask.any():
                # Padded frames are filled with pad_value. (The reference ran a dummy forward pass on
                # zeros every call just to learn the output shape; the shape is taken from the real pass.)
                valid = self.forward(out[~pad_mask])
                temp = torch.full((b * t, *valid.shape[1:]), float(self.pad_value), device=input.device,
                                  dtype=valid.dtype)
                temp[~pad_mask] = valid
                out = temp
            else:
                out = self.forward(out)
        else:
            out = self.forward(out)
        _, c, h, w = out.shape
        return out.view(b, t, c, h, w)


class ConvLayer(nn.Module):
    def __init__(
        self,
        nkernels,
        norm="batch",
        k=3,
        s=1,
        p=1,
        n_groups=4,
        last_relu=True,
        padding_mode="reflect",
    ):
        super().__init__()
        if norm == "batch":
            norm_layer = nn.BatchNorm2d
        elif norm == "instance":
            norm_layer = nn.InstanceNorm2d
        elif norm == "group":
            norm_layer = lambda num_feats: nn.GroupNorm(num_channels=num_feats, num_groups=n_groups)
        else:
            norm_layer = None

        layers = []
        for i in range(len(nkernels) - 1):
            layers.append(
                nn.Conv2d(
                    in_channels=nkernels[i],
                    out_channels=nkernels[i + 1],
                    kernel_size=k,
                    padding=p,
                    stride=s,
                    padding_mode=padding_mode,
                )
            )
            if norm_layer is not None:
                layers.append(norm_layer(nkernels[i + 1]))
            if last_relu:
                layers.append(nn.ReLU())
            elif i < len(nkernels) - 2:
                layers.append(nn.ReLU())
        self.conv = nn.Sequential(*layers)

    def forward(self, input):
        return self.conv(input)


class ConvBlock(TemporallySharedBlock):
    def __init__(self, nkernels, pad_value=None, norm="batch", last_relu=True, padding_mode="reflect"):
        super().__init__(pad_value=pad_value)
        self.conv = ConvLayer(
            nkernels=nkernels,
            norm=norm,
            last_relu=last_relu,
            padding_mode=padding_mode,
        )

    def forward(self, input):
        return self.conv(input)


class DownConvBlock(TemporallySharedBlock):
    def __init__(self, d_in, d_out, k, s, p, pad_value=None, norm="batch", padding_mode="reflect"):
        super().__init__(pad_value=pad_value)
        self.down = ConvLayer(
            nkernels=[d_in, d_in],
            norm=norm,
            k=k,
            s=s,
            p=p,
            padding_mode=padding_mode,
        )
        self.conv1 = ConvLayer(nkernels=[d_in, d_out], norm=norm, padding_mode=padding_mode)
        self.conv2 = ConvLayer(nkernels=[d_out, d_out], norm=norm, padding_mode=padding_mode)

    def forward(self, input):
        out = self.down(input)
        out = self.conv1(out)
        out = out + self.conv2(out)
        return out


class UpConvBlock(nn.Module):
    def __init__(self, d_in, d_out, k, s, p, norm="batch", d_skip=None, padding_mode="reflect"):
        super().__init__()
        d = d_out if d_skip is None else d_skip
        self.skip_conv = nn.Sequential(
            nn.Conv2d(in_channels=d, out_channels=d, kernel_size=1),
            nn.BatchNorm2d(d),
            nn.ReLU(),
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(
                in_channels=d_in,
                out_channels=d_out,
                kernel_size=k,
                stride=s,
                padding=p,
            ),
            nn.BatchNorm2d(d_out),
            nn.ReLU(),
        )
        self.conv1 = ConvLayer(nkernels=[d_out + d, d_out], norm=norm, padding_mode=padding_mode)
        self.conv2 = ConvLayer(nkernels=[d_out, d_out], norm=norm, padding_mode=padding_mode)

    def forward(self, input, skip):
        out = self.up(input)
        if out.shape[-2:] != skip.shape[-2:]:
            out = nn.functional.interpolate(out, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        out = torch.cat([out, self.skip_conv(skip)], dim=1)
        out = self.conv1(out)
        out = out + self.conv2(out)
        return out


class TemporalAggregator(nn.Module):
    def __init__(self, mode="mean"):
        super().__init__()
        self.mode = mode

    def forward(self, x, pad_mask=None, attn_mask=None):
        if self.mode == "att_group":
            n_heads, b, t, h, w = attn_mask.shape
            attn = attn_mask.view(n_heads * b, t, h, w)
            if x.shape[-2] > w:
                attn = nn.Upsample(size=x.shape[-2:], mode="bilinear", align_corners=False)(attn)
            else:
                attn = nn.AvgPool2d(kernel_size=w // x.shape[-2])(attn)
            attn = attn.view(n_heads, b, t, *x.shape[-2:])
            if pad_mask is not None and pad_mask.any():
                attn = attn * (~pad_mask).float()[None, :, :, None, None]
            out = torch.stack(x.chunk(n_heads, dim=2))
            out = attn[:, :, :, None, :, :] * out
            out = out.sum(dim=2)
            return torch.cat([group for group in out], dim=1)

        if self.mode == "att_mean":
            attn = attn_mask.mean(dim=0)
            attn = nn.Upsample(size=x.shape[-2:], mode="bilinear", align_corners=False)(attn)
            if pad_mask is not None and pad_mask.any():
                attn = attn * (~pad_mask).float()[:, :, None, None]
            return (x * attn[:, :, None, :, :]).sum(dim=1)

        if self.mode == "mean":
            if pad_mask is not None and pad_mask.any():
                out = x * (~pad_mask).float()[:, :, None, None, None]
                return out.sum(dim=1) / (~pad_mask).sum(dim=1)[:, None, None, None].clamp_min(1)
            return x.mean(dim=1)

        raise ValueError(f"Unknown aggregation mode: {self.mode}")


class UTAE(nn.Module):
    def __init__(
        self,
        in_channels=6,
        n_classes=2,
        timesteps=4,
        input_dim=None,
        encoder_widths=(64, 64, 64, 128),
        decoder_widths=(32, 32, 64, 128),
        out_conv=None,
        str_conv_k=4,
        str_conv_s=2,
        str_conv_p=1,
        agg_mode="att_group",
        encoder_norm="group",
        n_head=16,
        n_heads=None,
        d_model=256,
        d_k=4,
        dropout=0.2,
        pad_value=0,
        padding_mode="reflect",
    ):
        super().__init__()
        input_dim = in_channels if input_dim is None else input_dim
        if n_heads is not None:
            n_head = n_heads
        out_conv = [32, n_classes] if out_conv is None else list(out_conv)

        self.timesteps = timesteps
        self.n_stages = len(encoder_widths)
        self.encoder_widths = list(encoder_widths)
        self.decoder_widths = list(decoder_widths)
        self.pad_value = pad_value
        if len(self.encoder_widths) != len(self.decoder_widths):
            raise ValueError("encoder_widths and decoder_widths must have the same length")
        if self.encoder_widths[-1] != self.decoder_widths[-1]:
            raise ValueError("Last encoder and decoder widths must match")
        if any(width % n_head != 0 for width in self.encoder_widths):
            raise ValueError("All encoder widths must be divisible by n_head for att_group aggregation")

        self.in_conv = ConvBlock(
            nkernels=[input_dim, self.encoder_widths[0], self.encoder_widths[0]],
            pad_value=pad_value,
            norm=encoder_norm,
            padding_mode=padding_mode,
        )
        self.down_blocks = nn.ModuleList(
            DownConvBlock(
                d_in=self.encoder_widths[i],
                d_out=self.encoder_widths[i + 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                pad_value=pad_value,
                norm=encoder_norm,
                padding_mode=padding_mode,
            )
            for i in range(self.n_stages - 1)
        )
        self.up_blocks = nn.ModuleList(
            UpConvBlock(
                d_in=self.decoder_widths[i],
                d_out=self.decoder_widths[i - 1],
                d_skip=self.encoder_widths[i - 1],
                k=str_conv_k,
                s=str_conv_s,
                p=str_conv_p,
                norm="batch",
                padding_mode=padding_mode,
            )
            for i in range(self.n_stages - 1, 0, -1)
        )
        self.temporal_encoder = LTAE2d(
            in_channels=self.encoder_widths[-1],
            d_model=d_model,
            n_head=n_head,
            mlp=[d_model, self.encoder_widths[-1]],
            return_att=True,
            d_k=d_k,
            dropout=dropout,
        )
        self.temporal_aggregator = TemporalAggregator(mode=agg_mode)
        # The reference applies BatchNorm + ReLU after every conv of out_conv, including the last one, i.e. to
        # the class logits (harmless for many-class argmax; for two classes it clamps both logits at 0 and
        # ties 12% of loss pixels). Here the last conv outputs raw logits.
        self.out_conv = nn.Sequential(
            ConvBlock(nkernels=[self.decoder_widths[0]] + out_conv[:-1], padding_mode=padding_mode),
            nn.Conv2d(out_conv[-2], out_conv[-1], kernel_size=3, padding=1, padding_mode=padding_mode),
        )

    def forward(self, input, batch_positions=None, return_att=False):
        # Repo input convention is (B, C, T, H, W); official U-TAE uses (B, T, C, H, W).
        input = input.permute(0, 2, 1, 3, 4).contiguous()
        pad_mask = (input == self.pad_value).all(dim=-1).all(dim=-1).all(dim=-1)

        out = self.in_conv.smart_forward(input)
        feature_maps = [out]
        for i in range(self.n_stages - 1):
            out = self.down_blocks[i].smart_forward(feature_maps[-1])
            feature_maps.append(out)

        out, att = self.temporal_encoder(
            feature_maps[-1],
            batch_positions=batch_positions,
            pad_mask=pad_mask,
        )

        for i in range(self.n_stages - 1):
            skip = self.temporal_aggregator(
                feature_maps[-(i + 2)],
                pad_mask=pad_mask,
                attn_mask=att,
            )
            out = self.up_blocks[i](out, skip)

        out = self.out_conv(out)
        if return_att:
            return out, att
        return out
