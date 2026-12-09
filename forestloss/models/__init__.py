"""Model registry: every model in the benchmark, by name.

Each entry: display name; the Prithvi architecture size, if any; whether that backbone starts from the
pretrained Prithvi weights (only then is it trained at a reduced LR, forestloss/optim.py); whether the
model uses BatchNorm (BatchNorm models train in fp32, see forestloss/protocol.py); and how to build it.
Optional, for Prithvi screens (docs/next_steps_2026-12-03.md, track A): norm ("dataset", the default,
or "prithvi": Prithvi's pretraining band statistics), focal_gamma (0, the default: plain CE) and crop
(train on random crop x crop windows; with build=_prithvi_2x, Prithvi sees each window enlarged 2x).
Every model sees all 4 dates (before / during / during / after), except the date ablation: dates=(0, 3) keeps
only before and after (data.ForestLossDataset(dates=...); the model is built for len(dates) frames).
"""
import copy
import os

import yaml

from forestloss import paths

N_CLASSES = 2
IN_CHANNELS = 6
NUM_FRAMES = 4
PRITHVI_WEIGHT_FILES = {
    # IBM-NASA released only the time/location (TL) checkpoint for 100M; its TL-only keys are ignored
    # (coords_encoding = []), so it behaves as a plain backbone.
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


def prithvi_config(size, num_frames=4):
    with open(os.path.join(paths.CONFIG_DIR, f"prithvi_{size}.yaml")) as f:
        cfg = copy.deepcopy(yaml.safe_load(f))
    cfg["num_frames"] = num_frames
    return cfg


def _prithvi(spec, num_frames, pretrained):
    from forestloss.models.prithvi import PrithviTemporalSeg
    size = spec["prithvi"]
    load = pretrained and spec["pretrained"]
    weights = os.path.join(paths.PRITHVI_WEIGHTS, PRITHVI_WEIGHT_FILES[size]) if load else None
    return PrithviTemporalSeg(prithvi_config(size, num_frames), prithvi_ckpt_path=weights, n_classes=N_CLASSES,
                              raw_bands=spec.get("raw_bands", True))


def _prithvi_2x(spec, num_frames, pretrained):
    from forestloss.models.prithvi import PrithviTemporalSeg2x
    load = pretrained and spec["pretrained"]
    weights = os.path.join(paths.PRITHVI_WEIGHTS, PRITHVI_WEIGHT_FILES[spec["prithvi"]]) if load else None
    return PrithviTemporalSeg2x(prithvi_config(spec["prithvi"], num_frames), prithvi_ckpt_path=weights,
                                n_classes=N_CLASSES, block=spec["crop"])


def _prithvi_msdiff(spec, num_frames, pretrained):
    from forestloss.models.prithvi_msdiff import PrithviMSDiff
    load = pretrained and spec["pretrained"]
    weights = os.path.join(paths.PRITHVI_WEIGHTS, PRITHVI_WEIGHT_FILES[spec["prithvi"]]) if load else None
    return PrithviMSDiff(prithvi_config(spec["prithvi"], num_frames), prithvi_ckpt_path=weights, n_classes=N_CLASSES)


MODELS = {
    # Pretrained Earth-observation foundation models
    "prithvi_300m": dict(display="Prithvi-300M", prithvi="300m", pretrained=True, batchnorm=False, build=_prithvi),
    "prithvi_100m": dict(display="Prithvi-100M", prithvi="100m", pretrained=True, batchnorm=False, build=_prithvi),
    # Track A screens: Prithvi-300M with one change each
    "prithvi_300m_prinorm": dict(display="Prithvi-300M (pretraining norm)", prithvi="300m", pretrained=True,
                                 batchnorm=False, build=_prithvi, norm="prithvi"),
    "prithvi_100m_prinorm": dict(display="Prithvi-100M (pretraining norm)", prithvi="100m", pretrained=True,
                                 batchnorm=False, build=_prithvi, norm="prithvi"),
    "prithvi_300m_focal": dict(display="Prithvi-300M (focal loss)", prithvi="300m", pretrained=True,
                               batchnorm=False, build=_prithvi, focal_gamma=2.0),
    "prithvi_300m_2x": dict(display="Prithvi-300M (2x resolution)", prithvi="300m", pretrained=True,
                            batchnorm=False, build=_prithvi_2x, crop=112),
    # Track B screen: multi-level temporal-difference decoder (forestloss/models/prithvi_msdiff.py)
    "prithvi_300m_msdiff": dict(display="Prithvi-300M (MSDiff)", prithvi="300m", pretrained=True,
                                batchnorm=False, build=_prithvi_msdiff),
    # Pretraining controls: the Prithvi architectures, randomly initialized
    "prithvi_300m_scratch": dict(display="Prithvi-300M (scratch)", prithvi="300m", pretrained=False,
                                 batchnorm=False, build=_prithvi),
    "prithvi_100m_scratch": dict(display="Prithvi-100M (scratch)", prithvi="100m", pretrained=False,
                                 batchnorm=False, build=_prithvi),
    # Ablation: no raw-band concatenation in the segmentation head (only upsampled ViT features)
    "prithvi_300m_prinorm_noraw": dict(display="Prithvi-300M (pretraining norm, no raw bands)", prithvi="300m",
                                       pretrained=True, batchnorm=False, build=_prithvi, norm="prithvi",
                                       raw_bands=False),
    "prithvi_300m_scratch_noraw": dict(display="Prithvi-300M (scratch, no raw bands)", prithvi="300m",
                                       pretrained=False, batchnorm=False, build=_prithvi, raw_bands=False),
    # Ablation: before and after dates only (no during dates)
    "prithvi_300m_prinorm_ba": dict(display="Prithvi-300M (before/after only)", prithvi="300m", pretrained=True,
                                    batchnorm=False, build=_prithvi, norm="prithvi", dates=(0, 3)),
    "prithvi_300m_scratch_ba": dict(display="Prithvi-300M (scratch, before/after only)", prithvi="300m",
                                    pretrained=False, batchnorm=False, build=_prithvi, dates=(0, 3)),
    "utae_ba": dict(display="U-TAE (before/after only)", prithvi=None, pretrained=False, batchnorm=True,
                    build=_utae, dates=(0, 3)),
    "unet3d_ba": dict(display="3D U-Net (before/after only)", prithvi=None, pretrained=False, batchnorm=True,
                      build=_unet3d, dates=(0, 3)),
    "unet2d_ba": dict(display="2D U-Net (before/after only)", prithvi=None, pretrained=False, batchnorm=True,
                      build=_unet2d, dates=(0, 3)),
    "tsvit_ba": dict(display="TSViT (before/after only)", prithvi=None, pretrained=False, batchnorm=False,
                     build=_tsvit, dates=(0, 3)),
    # Spatio-temporal Transformer trained from scratch
    "tsvit": dict(display="TSViT", prithvi=None, pretrained=False, batchnorm=False, build=_tsvit),
    # Spatio-temporal CNNs
    "utae": dict(display="U-TAE", prithvi=None, pretrained=False, batchnorm=True, build=_utae),
    "unet3d": dict(display="3D U-Net", prithvi=None, pretrained=False, batchnorm=True, build=_unet3d),
    "unet2d": dict(display="2D U-Net", prithvi=None, pretrained=False, batchnorm=True, build=_unet2d),
}


def forward(model, inputs, batch):
    """model(inputs); TSViT also takes each date's day of year."""
    if getattr(model, "uses_nrt_dates", False):
        return model(inputs, doys=batch["doys"].to(inputs.device))
    return model(inputs)


def data_kwargs(name):
    """ForestLossDataset keyword arguments that depend on the model: input normalization and dates."""
    spec = MODELS[name]
    return dict(norm=spec.get("norm", "dataset"), dates=spec.get("dates"))


def build_model(name, pretrained=True):
    """Build model `name`. pretrained=False skips loading Prithvi weights (e.g. before loading a checkpoint)."""
    spec = MODELS[name]
    return spec["build"](spec, len(spec["dates"]) if "dates" in spec else NUM_FRAMES, pretrained)
