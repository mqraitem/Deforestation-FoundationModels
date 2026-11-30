"""Model registry: every model in the benchmark, by name.

Each entry: display name, which dates it sees ("full" = before/during/during/after, "endpoints" =
before/after), whether it has a pretrained Prithvi backbone (size), whether it uses BatchNorm (BatchNorm
models train in fp32, see forestloss/protocol.py), and how to build it.
"""
import copy
import os

import yaml

from forestloss import paths

N_CLASSES = 2
IN_CHANNELS = 6
TIMESTEPS = {"full": 4, "endpoints": 2}
PRITHVI_WEIGHT_FILES = {
    # IBM-NASA released only the time/location (TL) checkpoints for tiny and 100M; their TL-only keys
    # are ignored (coords_encoding = []), so all three behave as plain backbones.
    "tiny": "Prithvi_EO_V2_tiny_TL.pt",
    "100m": "Prithvi_EO_V2_100M_TL.pt",
    "300m": "Prithvi_EO_V2_300M.pt",
}


def _utae(spec, num_frames, pretrained):
    from forestloss.models.utae import UTAE
    return UTAE(in_channels=IN_CHANNELS, n_classes=N_CLASSES, timesteps=num_frames,
                encoder_widths=(64, 64, 64, 128), decoder_widths=(32, 32, 64, 128),
                n_head=16, d_k=4, dropout=0.2)


def _unet3d(spec, num_frames, pretrained):
    from forestloss.models.unet3d import UNet3D
    return UNet3D(in_channel=IN_CHANNELS, n_classes=N_CLASSES, timesteps=num_frames, dropout=0.1)


def _unet2d(spec, num_frames, pretrained):
    from forestloss.models.unet2d import UNet2D
    return UNet2D(in_channels=IN_CHANNELS, timesteps=num_frames, n_classes=N_CLASSES, base_ch=64)


def _tsvit(spec, num_frames, pretrained):
    from forestloss.models.tsvit import TSViT
    return TSViT(in_channels=IN_CHANNELS, n_classes=N_CLASSES, image_size=224, patch_size=16,
                 num_frames=num_frames, dim=128, temporal_depth=4, spatial_depth=2, heads=4,
                 dim_head=32, dropout=0.0, emb_dropout=0.0)


def _local_unet(spec, num_frames, pretrained):
    from forestloss.models.local_cnn import LocalUNetSeg
    return LocalUNetSeg(in_channels=IN_CHANNELS, n_classes=N_CLASSES, base_ch=32, feature_ch=128)


def _liteta_noprithvi(spec, num_frames, pretrained):
    from forestloss.models.local_cnn import LiteTANoPrithviSeg
    return LiteTANoPrithviSeg(in_channels=IN_CHANNELS, n_classes=N_CLASSES, num_frames=num_frames,
                              base_ch=32, feature_ch=128)


def _endpoint_cd(spec, num_frames, pretrained):
    from forestloss.models.change_detection import EndpointChangeDetector
    return EndpointChangeDetector(variant=spec["cd_variant"], in_channels=IN_CHANNELS, n_classes=N_CLASSES)


def prithvi_config(size, num_frames=4):
    with open(os.path.join(paths.CONFIG_DIR, f"prithvi_{size}.yaml")) as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    cfg["num_frames"] = num_frames
    return cfg


def _prithvi(spec, num_frames, pretrained):
    from forestloss.models.prithvi import PrithviTemporalSeg
    size = spec["prithvi"]
    weights = os.path.join(paths.PRITHVI_WEIGHTS, PRITHVI_WEIGHT_FILES[size]) if pretrained else None
    return PrithviTemporalSeg(prithvi_config(size, num_frames), prithvi_ckpt_path=weights, n_classes=N_CLASSES)


MODELS = {
    # Reported in results/v1_2026-11-30
    "prithvi_300m": dict(display="Prithvi-300M", dates="full", prithvi="300m", batchnorm=False, build=_prithvi),
    "prithvi_100m": dict(display="Prithvi-100M", dates="full", prithvi="100m", batchnorm=False, build=_prithvi),
    "utae": dict(display="U-TAE", dates="full", prithvi=None, batchnorm=True, build=_utae),
    "unet3d": dict(display="3D U-Net", dates="full", prithvi=None, batchnorm=True, build=_unet3d),
    "unet2d": dict(display="2D U-Net", dates="full", prithvi=None, batchnorm=True, build=_unet2d),
    # Planned (results/v1_2026-11-30/summary.md, section 6)
    "prithvi_tiny": dict(display="Prithvi-tiny", dates="full", prithvi="tiny", batchnorm=False, build=_prithvi),
    "tsvit": dict(display="TSViT", dates="full", prithvi=None, batchnorm=False, build=_tsvit),
    "local_unet": dict(display="Lite Temporal U-Net", dates="full", prithvi=None, batchnorm=True, build=_local_unet),
    "liteta_noprithvi": dict(display="LiteTA (no Prithvi)", dates="full", prithvi=None, batchnorm=True,
                             build=_liteta_noprithvi),
    "fc_siam_diff": dict(display="FC-Siam-diff", dates="endpoints", prithvi=None, batchnorm=True,
                         build=_endpoint_cd, cd_variant="fc_siam_diff"),
    "tinycd": dict(display="TinyCD", dates="endpoints", prithvi=None, batchnorm=True,
                   build=_endpoint_cd, cd_variant="tinycd"),
    "bit": dict(display="BIT", dates="endpoints", prithvi=None, batchnorm=True,
                build=_endpoint_cd, cd_variant="bit"),
}


def forward(model, inputs, batch):
    """model(inputs); TSViT also takes each date's day of year."""
    if getattr(model, "uses_nrt_dates", False):
        return model(inputs, doys=batch["doys"].to(inputs.device))
    return model(inputs)


def build_model(name, pretrained=True):
    """Build model `name`. pretrained=False skips loading Prithvi weights (e.g. before loading a checkpoint)."""
    spec = MODELS[name]
    return spec["build"](spec, TIMESTEPS[spec["dates"]], pretrained)
