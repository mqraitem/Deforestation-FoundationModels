"""Prithvi-EO V2 segmentation model (summary section 3, "Models Evaluated").

1. Prithvi ViT encoder on all 4 dates jointly; features of the final block.
2. Reshape tokens to (B, embed_dim, T, H/16, W/16).
3. Four Conv3D blocks upsample 2x each, to (B, embed_dim/8, T, H, W).
4. Concatenate the normalized raw bands (raw-band skip connection).
5. 3D temporal fusion head collapses time to (B, n_classes, H, W).
"""
import copy

import torch
import torch.nn as nn

from forestloss.models.prithvi_mae_temporal import PrithviMAE


class ChannelLayerNorm3D(nn.Module):
    """LayerNorm over channels for 5D tensors (B, C, T, H, W)."""

    def __init__(self, num_channels):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 4, 1)).permute(0, 4, 1, 2, 3)


class PrithviReshape3D(nn.Module):
    """Reshape backbone tokens to (B, embed_dim, T, H_patches, W_patches)."""

    def __init__(self, patch_size, input_size, num_frames):
        super().__init__()
        self.num_frames = num_frames
        self.spatial_size = int(input_size / patch_size[-1])

    def forward(self, latent):
        latent = latent[:, 1:, :]  # remove CLS token
        B, _, D = latent.shape
        H = W = self.spatial_size
        return latent.reshape(B, self.num_frames, H, W, D).permute(0, 4, 1, 2, 3)


class Conv3DTemporalSpatialBlock(nn.Module):
    """ConvTranspose3D for 2x spatial upsampling + Conv3D refinement."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose3d(in_ch, out_ch, kernel_size=(1, 2, 2), stride=(1, 2, 2)),
            ChannelLayerNorm3D(out_ch),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Conv3d(out_ch, out_ch, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            ChannelLayerNorm3D(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class TemporalFusionHead(nn.Module):
    """3D conv fusion + learned temporal collapse: (B, C, T, H, W) -> (B, n_classes, H, W)."""

    def __init__(self, in_ch, n_classes=2, n_layers=2, num_frames=4):
        super().__init__()
        layers = []
        for _ in range(n_layers):
            layers.extend([
                nn.Conv3d(in_ch, in_ch, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
                ChannelLayerNorm3D(in_ch),
                nn.ReLU(inplace=True),
                nn.Identity(),  # kept so parameter names match the trained checkpoints
            ])
        self.layers = nn.Sequential(*layers)
        self.temporal_proj = nn.Conv3d(in_ch, n_classes, kernel_size=(num_frames, 1, 1))

    def forward(self, x):
        return self.temporal_proj(self.layers(x)).squeeze(2)


class PrithviBackbone(nn.Module):
    """Prithvi MAE encoder; returns the final transformer block's tokens."""

    def __init__(self, prithvi_params: dict, prithvi_ckpt_path: str = None):
        super().__init__()
        self.model = PrithviMAE(**prithvi_params)
        if prithvi_ckpt_path is not None:
            self._load(prithvi_ckpt_path, prithvi_params)

    def _load(self, path, prithvi_params):
        checkpoint = torch.load(path, weights_only=False)
        if "encoder.pos_embed" not in checkpoint.keys():
            checkpoint = checkpoint["model" if "model" in checkpoint.keys() else "state_dict"]
        own = self.model.state_dict()
        for k in list(checkpoint.keys()):
            if (prithvi_params.get("encoder_only", True) and "decoder" in k) or "pos_embed" in k:
                del checkpoint[k]
            elif "prithvi" in k:
                checkpoint[k.replace("prithvi.", "")] = checkpoint[k]
            elif k in own and checkpoint[k].shape != own[k].shape:
                print(f"Warning: size mismatch for layer {k}, deleting: {checkpoint[k].shape} != {own[k].shape}")
                del checkpoint[k]
        # strict=False: pos_embed is recomputed as sin-cos, and the 100M checkpoint carries
        # time/location-encoder keys this model does not use. Anything else missing is an error.
        result = self.model.load_state_dict(checkpoint, strict=False)
        missing = [k for k in result.missing_keys if "pos_embed" not in k]
        if missing:
            raise RuntimeError(f"Prithvi checkpoint {path} is missing {len(missing)} weights, e.g. {missing[:5]}")
        if result.unexpected_keys:
            print(f"Prithvi checkpoint: ignored {len(result.unexpected_keys)} unexpected keys, "
                  f"e.g. {result.unexpected_keys[:5]}")
        print(f"Loaded Prithvi weights from {path}")

    def forward(self, chip):
        return self.model.forward_features(chip, None, None)  # (B, 1 + T*Hp*Wp, embed_dim)


class PrithviTemporalSeg(nn.Module):
    def __init__(self, prithvi_params: dict, prithvi_ckpt_path: str = None, n_classes: int = 2, n_layers: int = 2,
                 raw_bands: bool = True):
        """raw_bands: concatenate the normalized input bands to the upsampled ViT features before the fusion
        head (default); False = ablation, the head sees only the ViT features."""
        super().__init__()
        self.raw_bands = raw_bands
        prithvi_params = copy.deepcopy(prithvi_params)
        prithvi_params["coords_encoding"] = []  # no time/location inputs
        self.backbone = PrithviBackbone(prithvi_params, prithvi_ckpt_path)

        embed_dim = prithvi_params["embed_dim"]
        num_frames = prithvi_params["num_frames"]
        in_chans = prithvi_params.get("in_chans", 6)
        self.reshaper = PrithviReshape3D(prithvi_params["patch_size"], prithvi_params["img_size"], num_frames)
        self.upscale_blocks = nn.Sequential(
            Conv3DTemporalSpatialBlock(embed_dim, embed_dim // 2),
            Conv3DTemporalSpatialBlock(embed_dim // 2, embed_dim // 4),
            Conv3DTemporalSpatialBlock(embed_dim // 4, embed_dim // 8),
            Conv3DTemporalSpatialBlock(embed_dim // 8, embed_dim // 8),
        )
        self.head = TemporalFusionHead(embed_dim // 8 + (in_chans if raw_bands else 0), n_classes, n_layers,
                                       num_frames=num_frames)

    def forward(self, x):  # x: (B, C, T, H, W), normalized bands
        features = self.upscale_blocks(self.reshaper(self.backbone(x)))
        return self.head(torch.cat([features, x], dim=1) if self.raw_bands else features)


class PrithviTemporalSeg2x(PrithviTemporalSeg):
    """Prithvi at 2x effective resolution: the input is cut into block x block windows, each enlarged
    2x (bilinear) to the model's img_size, and the logits are averaged back down 2x and stitched. Each
    16 x 16 token then covers 8 x 8 input pixels. Training uses block-sized crops (one window); a full
    224 x 224 tile is 4 windows. Parameter names are those of PrithviTemporalSeg."""

    def __init__(self, *args, block=112, **kwargs):
        super().__init__(*args, **kwargs)
        self.block = block

    def forward(self, x):  # x: (B, C, T, H, W), H and W multiples of block
        b, c, t, h, w = x.shape
        k = self.block
        nh, nw = h // k, w // k
        win = x.reshape(b, c, t, nh, k, nw, k).permute(0, 3, 5, 1, 2, 4, 6).reshape(b * nh * nw, c, t, k, k)
        win = nn.functional.interpolate(win, scale_factor=(1, 2, 2), mode="trilinear", align_corners=False)
        # windows in chunks of the input batch size, so memory stays that of a normal batch
        out = torch.cat([nn.functional.avg_pool2d(super(PrithviTemporalSeg2x, self).forward(w), 2)
                         for w in win.split(b)])  # (b * nh * nw, n_classes, k, k)
        n = out.shape[1]
        return out.reshape(b, nh, nw, n, k, k).permute(0, 3, 1, 4, 2, 5).reshape(b, n, h, w)
