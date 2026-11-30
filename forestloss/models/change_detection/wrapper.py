import torch.nn as nn

from .bit import BITChangeDetector
from .fc_siam import FCSiamDiff
from .tinycd import TinyCD


class EndpointChangeDetector(nn.Module):
    """Adapter from NRT tensors (B,C,T,H,W) to bi-temporal CD models."""

    def __init__(self, variant, in_channels=6, n_classes=2):
        super().__init__()
        self.variant = variant
        if variant == "fc_siam_diff":
            self.model = FCSiamDiff(in_channels=in_channels, n_classes=n_classes)
        elif variant == "bit":
            self.model = BITChangeDetector(in_channels=in_channels, n_classes=n_classes)
        elif variant == "tinycd":
            self.model = TinyCD(in_channels=in_channels, n_classes=n_classes)
        else:
            raise ValueError(f"Unknown endpoint CD variant: {variant}")

    def forward(self, x):
        if x.shape[2] != 2:
            raise ValueError(
                f"{self.variant} expects temporal_context=endpoints with T=2; got T={x.shape[2]}"
            )
        before = x[:, :, 0]
        after = x[:, :, 1]
        return self.model(before, after)
