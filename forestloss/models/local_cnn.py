"""Lightweight temporal CNN baselines (summary section 6, planned baselines).

TemporalLocalCNNBranch: a small 2D U-Net shared across dates, fused over time by per-pixel attention.
  - LocalUNetSeg ("local_unet"): that branch plus a 2D segmentation head.
  - LiteTANoPrithviSeg ("liteta_noprithvi"): the branch output broadcast over the dates, concatenated
    with the normalized raw bands and decoded by the same 3D temporal head as the Prithvi models.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from forestloss.models.prithvi import TemporalFusionHead

class Conv2DBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(self, x):
        return self.block(x)


class TemporalAttentionFusion2D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        hidden = max(1, channels // 4)
        self.score = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )

    def forward(self, x):
        # x: B,T,C,H,W
        b, t, c, h, w = x.shape
        scores = self.score(x.reshape(b * t, c, h, w)).view(b, t, 1, h, w)
        weights = scores.softmax(dim=1)
        return (x * weights).sum(dim=1)


class TemporalLocalCNNBranch(nn.Module):
    """Small shared-2D temporal U-Net branch producing one local detail map."""

    def __init__(self, in_chans=6, base_ch=32, out_ch=128, dropout=0.0):
        super().__init__()
        self.enc0 = Conv2DBlock(in_chans, base_ch, dropout=dropout)
        self.down1 = nn.Sequential(
            nn.MaxPool2d(2),
            Conv2DBlock(base_ch, base_ch * 2, dropout=dropout),
        )
        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            Conv2DBlock(base_ch * 2, base_ch * 4, dropout=dropout),
        )
        self.up1 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec1 = Conv2DBlock(base_ch * 4, base_ch * 2, dropout=dropout)
        self.up0 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec0 = Conv2DBlock(base_ch * 2, base_ch, dropout=dropout)
        self.temporal_fuse = TemporalAttentionFusion2D(base_ch)
        self.out_proj = nn.Sequential(
            nn.Conv2d(base_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
            nn.Dropout2d(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(self, x):
        # x: B,C,T,H,W
        b, c, t, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)

        e0 = self.enc0(x)
        e1 = self.down1(e0)
        e2 = self.down2(e1)
        d1 = self.up1(e2)
        if d1.shape[-2:] != e1.shape[-2:]:
            d1 = F.interpolate(d1, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        d0 = self.up0(d1)
        if d0.shape[-2:] != e0.shape[-2:]:
            d0 = F.interpolate(d0, size=e0.shape[-2:], mode="bilinear", align_corners=False)
        d0 = self.dec0(torch.cat([d0, e0], dim=1))

        _, ch, fh, fw = d0.shape
        d0 = d0.view(b, t, ch, fh, fw)
        return self.out_proj(self.temporal_fuse(d0))


class LocalUNetSeg(nn.Module):
    """The local branch plus a 2D segmentation head."""

    def __init__(self, in_channels=6, n_classes=2, base_ch=32, feature_ch=128):
        super().__init__()
        self.local_branch = TemporalLocalCNNBranch(
            in_chans=in_channels,
            base_ch=base_ch,
            out_ch=feature_ch,
        )
        self.head = nn.Sequential(
            nn.Conv2d(feature_ch, feature_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(feature_ch),
            nn.GELU(),
            nn.Conv2d(feature_ch, n_classes, kernel_size=1),
        )

    def forward(self, x):
        return self.head(self.local_branch(x))


class LiteTANoPrithviSeg(nn.Module):
    """Local branch map (feature_ch, time-collapsed) broadcast over the dates, concatenated with the
    normalized raw bands, and decoded by the Prithvi models' 3D temporal head: the Prithvi head
    without the ViT backbone."""

    def __init__(self, in_channels=6, n_classes=2, num_frames=4, base_ch=32, feature_ch=128, n_layers=2):
        super().__init__()
        self.local_branch = TemporalLocalCNNBranch(in_chans=in_channels, base_ch=base_ch, out_ch=feature_ch)
        self.head = TemporalFusionHead(feature_ch + in_channels, n_classes, n_layers, num_frames=num_frames)

    def forward(self, x):
        # x: B, C, T, H, W
        local = self.local_branch(x)
        local = local.unsqueeze(2).expand(-1, -1, x.shape[2], -1, -1)
        return self.head(torch.cat([local, x], dim=1))
