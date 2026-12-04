"""Prithvi-MSDiff (docs/next_steps_2026-12-03.md, track B1): Prithvi-EO V2 with a multi-level
temporal-difference decoder.

1. Prithvi ViT encoder on all 4 dates; tokens of 4 blocks (6, 12, 18, 24 of 24), before the final norm.
2. Per level, per-date token maps anchored to the before date: F_t - F_before for each later date,
   |F_after - F_before|, and F_before as context; LayerNorm, then a 1x1 projection.
3. Top-down decoder (UNETR-style): the deepest level at 1/16 resolution, each shallower level enlarged
   bilinearly to the next scale (1/8, 1/4, 1/2) and added; residual Conv + LayerNorm + GELU blocks.
4. At full resolution, the normalized bands of every date and their differences to before (42
   channels) are concatenated, followed by two residual blocks and a 1x1 classifier.
The backbone sits under "backbone." like PrithviTemporalSeg, so it trains at the reduced Prithvi LR.
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from forestloss.models.prithvi import PrithviBackbone


class LayerNorm2d(nn.Module):
    """LayerNorm over channels of (B, C, H, W)."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ResBlock(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv1, self.norm1 = nn.Conv2d(c_in, c_out, 3, padding=1), LayerNorm2d(c_out)
        self.conv2, self.norm2 = nn.Conv2d(c_out, c_out, 3, padding=1), LayerNorm2d(c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = F.gelu(self.norm1(self.conv1(x)))
        return F.gelu(self.norm2(self.conv2(h)) + self.skip(x))


class TemporalDifference(nn.Module):
    """Tokens (B, 1 + T*N, D) of one level -> (B, out, Hp, Wp) change features anchored to date 0."""

    def __init__(self, dim, out, num_frames):
        super().__init__()
        self.num_frames = num_frames
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Sequential(nn.Conv2d(dim * (num_frames + 1), out, 1), LayerNorm2d(out), nn.GELU())

    def forward(self, tokens, hp, wp):
        b, _, d = tokens.shape
        f = self.norm(tokens[:, 1:]).reshape(b, self.num_frames, hp, wp, d)
        before = f[:, 0]
        parts = [f[:, t] - before for t in range(1, self.num_frames)] + [(f[:, -1] - before).abs(), before]
        return self.proj(torch.cat(parts, dim=-1).permute(0, 3, 1, 2))


class PrithviMSDiff(nn.Module):
    WIDTHS = (256, 256, 128, 64)  # decoder width at 1/16, 1/8, 1/4, 1/2 resolution

    def __init__(self, prithvi_params: dict, prithvi_ckpt_path: str = None, n_classes: int = 2, head_width: int = 32):
        super().__init__()
        prithvi_params = copy.deepcopy(prithvi_params)
        prithvi_params["coords_encoding"] = []  # no time/location inputs
        self.backbone = PrithviBackbone(prithvi_params, prithvi_ckpt_path)
        dim, depth = prithvi_params["embed_dim"], prithvi_params["depth"]
        self.num_frames, self.patch = prithvi_params["num_frames"], prithvi_params["patch_size"][-1]
        in_chans = prithvi_params.get("in_chans", 6)
        step = depth // 4
        self.levels = [step * (i + 1) - 1 for i in range(4)][::-1]  # deepest first: 23, 17, 11, 5
        self.lateral = nn.ModuleList(TemporalDifference(dim, w, self.num_frames) for w in self.WIDTHS)
        widths = (self.WIDTHS[0],) + self.WIDTHS
        self.decode = nn.ModuleList(ResBlock(widths[i], widths[i + 1]) for i in range(4))
        raw = in_chans * (2 * self.num_frames - 1)  # every date + each later date minus before
        self.head = nn.Sequential(ResBlock(self.WIDTHS[-1] + raw, head_width), ResBlock(head_width, head_width),
                                  nn.Conv2d(head_width, n_classes, 1))

    def forward(self, x):  # x: (B, C, T, H, W), normalized bands
        b, c, t, h, w = x.shape
        hp, wp = h // self.patch, w // self.patch
        feats = self.backbone.model.forward_features_multilevel(x, None, None, feature_indices=sorted(self.levels))
        by_level = dict(zip(sorted(self.levels), feats))
        y = None
        for i, (level, lateral, decode) in enumerate(zip(self.levels, self.lateral, self.decode)):
            size = (hp * 2 ** i, wp * 2 ** i)
            m = F.interpolate(lateral(by_level[level], hp, wp), size=size, mode="bilinear", align_corners=False) if i else lateral(by_level[level], hp, wp)
            y = decode(m) if y is None else decode(F.interpolate(y, size=size, mode="bilinear", align_corners=False)) + m
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        raw = torch.cat([x[:, :, i] for i in range(t)] + [x[:, :, i] - x[:, :, 0] for i in range(1, t)], dim=1)
        return self.head(torch.cat([y, raw], dim=1))
