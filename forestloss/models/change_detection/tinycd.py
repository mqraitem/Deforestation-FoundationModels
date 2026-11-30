from typing import List, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torchvision import models


# Adapted from TinyCD in:
# https://github.com/AndreaCodegoni/Tiny_model_4_CD/blob/main/models/change_classifier.py
# https://github.com/AndreaCodegoni/Tiny_model_4_CD/blob/main/models/layers.py
#
# Local alignment notes:
# - The original first mixing block maps RGB before/after pairs to 3 channels
#   before EfficientNet. Here it maps 6-band HLS before/after pairs to 3
#   pseudo-image channels, preserving the original EfficientNet interface.
# - The final Sigmoid is omitted and replaced by a 2-class logits head.


class PixelwiseLinear(nn.Module):
    def __init__(self, fin: List[int], fout: List[int], last_activation: nn.Module = None):
        super().__init__()
        assert len(fout) == len(fin)
        n = len(fin)
        self.layers = nn.Sequential(*[
            nn.Sequential(
                nn.Conv2d(fin[i], fout[i], kernel_size=1, bias=True),
                nn.PReLU() if i < n - 1 or last_activation is None else last_activation,
            )
            for i in range(n)
        ])

    def forward(self, x):
        return self.layers(x)


class MixingBlock(nn.Module):
    def __init__(self, ch_in, ch_out):
        super().__init__()
        self.convmix = nn.Sequential(
            nn.Conv2d(ch_in, ch_out, 3, groups=ch_out, padding=1),
            nn.PReLU(),
            nn.InstanceNorm2d(ch_out),
        )

    def forward(self, x, y):
        mixed = torch.stack((x, y), dim=2)
        mixed = torch.reshape(mixed, (x.shape[0], -1, x.shape[2], x.shape[3]))
        return self.convmix(mixed)


class MixingMaskAttentionBlock(nn.Module):
    def __init__(self, ch_in, ch_out, fin, fout, generate_masked=False):
        super().__init__()
        self.mixing = MixingBlock(ch_in, ch_out)
        self.linear = PixelwiseLinear(fin, fout)
        self.final_normalization = nn.InstanceNorm2d(ch_out) if generate_masked else None
        self.mixing_out = MixingBlock(ch_in, ch_out) if generate_masked else None

    def forward(self, x, y):
        z_mix = self.mixing(x, y)
        z = self.linear(z_mix)
        if self.mixing_out is None:
            return z
        return self.final_normalization(self.mixing_out(x, y) * z)


class UpMask(nn.Module):
    def __init__(self, scale_factor, nin, nout):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=scale_factor, mode="bilinear", align_corners=True)
        self.convolution = nn.Sequential(
            nn.Conv2d(nin, nin, 3, 1, groups=nin, padding=1),
            nn.PReLU(),
            nn.InstanceNorm2d(nin),
            nn.Conv2d(nin, nout, kernel_size=1, stride=1),
            nn.PReLU(),
            nn.InstanceNorm2d(nout),
        )

    def forward(self, x: Tensor, y: Optional[Tensor] = None):
        x = self.upsample(x)
        if y is not None:
            x = x * y
        return self.convolution(x)


def efficientnet_b4_features():
    try:
        return models.efficientnet_b4(weights=None).features
    except TypeError:
        return models.efficientnet_b4(pretrained=False).features


class TinyCD(nn.Module):
    def __init__(self, in_channels=6, n_classes=2, freeze_backbone=False):
        super().__init__()
        if in_channels != 6:
            raise ValueError("TinyCD port expects 6-channel HLS endpoints.")
        self.backbone = self._get_backbone(in_channels, freeze_backbone)
        self.first_mix = MixingMaskAttentionBlock(12, 3, [3, 10, 5], [10, 5, 1])
        self.mixing_mask = nn.ModuleList([
            MixingMaskAttentionBlock(48, 24, [24, 12, 6], [12, 6, 1]),
            MixingMaskAttentionBlock(64, 32, [32, 16, 8], [16, 8, 1]),
            MixingBlock(112, 56),
        ])
        self.up = nn.ModuleList([
            UpMask(2, 56, 64),
            UpMask(2, 64, 64),
            UpMask(2, 64, 32),
        ])
        self.classify = PixelwiseLinear([32, 16, 8], [16, 8, n_classes])

    @staticmethod
    def _get_backbone(in_channels, freeze_backbone):
        entire_model = efficientnet_b4_features()
        stem_conv = entire_model[0][0]
        entire_model[0][0] = nn.Conv2d(
            in_channels,
            stem_conv.out_channels,
            kernel_size=stem_conv.kernel_size,
            stride=stem_conv.stride,
            padding=stem_conv.padding,
            bias=False,
        )
        derived_model = nn.ModuleList([])
        for name, layer in entire_model.named_children():
            derived_model.append(layer)
            if name == "3":
                break
        if freeze_backbone:
            for param in derived_model.parameters():
                param.requires_grad = False
        return derived_model

    def encode(self, ref, test):
        features = [self.first_mix(ref, test)]
        for idx, layer in enumerate(self.backbone):
            ref, test = layer(ref), layer(test)
            if idx != 0:
                features.append(self.mixing_mask[idx - 1](ref, test))
        return features

    def decode(self, features):
        x = features[-1]
        for i, j in enumerate(range(-2, -5, -1)):
            x = self.up[i](x, features[j])
        return x

    def forward(self, ref, test):
        return self.classify(self.decode(self.encode(ref, test)))
