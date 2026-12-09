"""Dataset (summary section 1): 4-date HLS chips and binary forest-loss labels.

Each sample is one 224x224 chip (tile id rNNN_cNNN) with four HLS images, ordered before / during /
during / after the 30-day alert window, 6 bands each, and one label raster (band 1: loss, band 2:
alert confidence). Files:
  <NRT_DATA>/hls/<source>_<MGRS>_<timestamp>_<phase>_<tile>.tif   bands 1-6 spectral, band 7 Fmask
  <NRT_DATA>/labels/alert_label_<tile>_p<period>_d<d0>-<d1>.tif
Tiles are assigned to training / validation / testing by split/nrt_<scheme>.json (split/make_split.py).

Preprocessing: per-band standardization with training-split statistics (nodata -> 0 after scaling);
loss components smaller than MIN_CC_SIZE pixels are labelled -1 (ignored by the loss and the metrics).
"""
import json
import os
import pickle
import random
import re
from datetime import date

import numpy as np
import rasterio
import torch
from scipy.ndimage import label as cc_label
from torch.utils.data import Dataset
from tqdm import tqdm

from forestloss import paths

TILE_SIZE = 224
NODATA_VALUE = -32768
IGNORE_INDEX = -1
SPLITS = ("training", "validation", "testing")

_LABEL_RE = re.compile(r"^alert_label_(?P<tile>r\d{3}_c\d{3})_p(?P<period>\d+)_d(?P<d0>\d+)-(?P<d1>\d+)\.tif$")
_HLS_RE = re.compile(
    r"^(?P<source>\d+)_(?P<mgrs>T[^_]+)_(?P<timestamp>\d{8}T\d+)_(?P<phase>before|during|after)_(?P<tile>r\d{3}_c\d{3})\.tif$")


# ----------------------------------------------------------------------------- samples and splits

def _ordered_dates(names):
    """The tile's HLS files ordered before, during, during, after; None unless exactly 1/2/1 exist."""
    records = [_HLS_RE.match(n).groupdict() | {"path": n} for n in names]
    by_phase = {p: sorted((r for r in records if r["phase"] == p), key=lambda r: r["timestamp"])
                for p in ("before", "during", "after")}
    if [len(by_phase[p]) for p in ("before", "during", "after")] != [1, 2, 1]:
        return None
    return [by_phase["before"][0], *by_phase["during"], by_phase["after"][0]]


def _day_of_year(timestamp):
    return date(int(timestamp[:4]), int(timestamp[4:6]), int(timestamp[6:8])).timetuple().tm_yday


def discover_samples():
    """All complete samples (one label, 1/2/1 HLS dates), sorted by tile id."""
    hls_dir, labels_dir = os.path.join(paths.NRT_DATA, "hls"), os.path.join(paths.NRT_DATA, "labels")
    labels, hls = {}, {}
    for name in os.listdir(labels_dir):
        if name.endswith(".tif"):
            labels.setdefault(_LABEL_RE.match(name).group("tile"), []).append(name)
    for name in os.listdir(hls_dir):
        if name.endswith(".tif"):
            hls.setdefault(_HLS_RE.match(name).group("tile"), []).append(name)
    samples = []
    for tile in sorted(set(labels) & set(hls)):
        dates = _ordered_dates(hls[tile]) if len(labels[tile]) == 1 else None
        if dates is None:
            continue
        samples.append({
            "sample_id": tile,
            "hls_paths": [os.path.join(hls_dir, d["path"]) for d in dates],
            "doys": [_day_of_year(d["timestamp"]) for d in dates],  # used by TSViT
            "label_path": os.path.join(labels_dir, labels[tile][0]),
        })
    return samples


def _cache_dir(split_scheme, data_percentage):
    return os.path.join(paths.CACHE_DIR, f"{split_scheme}_datapct-{data_percentage:g}")


def get_samples(split, split_scheme, data_percentage=1.0):
    """Samples of one split, in a fixed shuffled order (seed 42).

    With data_percentage < 1, training keeps the first data_percentage of that order; validation and
    testing are always complete, so selection and the report use the same tiles at every data size.
    """
    cache = os.path.join(_cache_dir(split_scheme, data_percentage), f"samples_{split}.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    with open(os.path.join(paths.SPLIT_DIR, f"nrt_{split_scheme}.json")) as f:
        assignment = json.load(f)["split"]
    samples = discover_samples()
    missing = [s["sample_id"] for s in samples if s["sample_id"] not in assignment]
    if missing:
        raise ValueError(f"{len(missing)} samples are not in split {split_scheme}, e.g. {missing[:3]}")
    out = {name: [] for name in SPLITS}
    for s in samples:  # sorted by sample_id
        out[assignment[s["sample_id"]]].append(s)
    rng = random.Random(42)
    for name in SPLITS:
        rng.shuffle(out[name])
    if data_percentage < 1.0:
        out["training"] = out["training"][:max(1, int(round(len(out["training"]) * data_percentage)))]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    for name in SPLITS:
        with open(os.path.join(os.path.dirname(cache), f"samples_{name}.pkl"), "wb") as f:
            pickle.dump(out[name], f)
    return out[split]


# ----------------------------------------------------------------------------- rasters

def _pad(arr, fill_value):
    arr = arr[..., :TILE_SIZE, :TILE_SIZE]
    if arr.shape[-2:] == (TILE_SIZE, TILE_SIZE):
        return arr
    out = np.full(arr.shape[:-2] + (TILE_SIZE, TILE_SIZE), fill_value, dtype=arr.dtype)
    out[..., :arr.shape[-2], :arr.shape[-1]] = arr
    return out


def load_hls(path):
    """(6, 224, 224) int16 bands, nodata kept as NODATA_VALUE."""
    with rasterio.open(path) as src:
        return _pad(src.read(indexes=list(range(1, 7))), NODATA_VALUE)


def fmask_to_contaminated(fmask):
    """1 for cirrus / cloud / adjacent / shadow / snow (HLS v2.0 Fmask bits 0-4) or nodata, else 0."""
    contaminated = (fmask.astype(np.uint16, copy=False) & 0b11111) != 0
    return (contaminated | (fmask == NODATA_VALUE)).astype(np.uint8)


def load_label(path, min_cc_size):
    """(224, 224) int64: 1 loss, 0 no loss, IGNORE_INDEX for loss components < min_cc_size pixels."""
    with rasterio.open(path) as src:
        loss = _pad(src.read(1), 0)
    return ignore_small_components(loss > 0, min_cc_size)


def ignore_small_components(mask, min_cc_size):
    out = mask.astype(bool).astype(np.int64)
    if min_cc_size <= 0 or not mask.any():
        return out
    labeled, n = cc_label(mask.astype(bool), structure=np.ones((3, 3), dtype=np.uint8))
    if n == 0:
        return out
    small = np.where(np.bincount(labeled.ravel()) < min_cc_size)[0]
    small = small[small > 0]
    if len(small):
        out[np.isin(labeled, small)] = IGNORE_INDEX
    return out


# ----------------------------------------------------------------------------- normalization

def band_stats(split_scheme, data_percentage=1.0):
    """Per-band mean and std over all valid pixels of all dates of the training split (cached)."""
    cache = os.path.join(_cache_dir(split_scheme, data_percentage), "band_stats.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    sums, sumsq, counts = np.zeros(6), np.zeros(6), np.zeros(6)
    for sample in tqdm(get_samples("training", split_scheme, data_percentage), desc="Band statistics"):
        for path in sample["hls_paths"]:
            img = load_hls(path).astype(np.float64)
            valid = img != NODATA_VALUE
            safe = np.where(valid, img, 0.0)
            sums += safe.reshape(6, -1).sum(axis=1)
            sumsq += (safe * safe).reshape(6, -1).sum(axis=1)
            counts += valid.reshape(6, -1).sum(axis=1)
    means = sums / np.clip(counts, 1, None)
    stds = np.sqrt(np.maximum(sumsq / np.clip(counts, 1, None) - means ** 2, 1e-12))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    with open(cache, "wb") as f:
        pickle.dump([means, stds], f)
    return means, stds


# Prithvi-EO V2 pretraining statistics (HLS reflectance x 10000; blue, green, red, NIR, SWIR1, SWIR2)
PRITHVI_MEANS = np.array([1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0])
PRITHVI_STDS = np.array([2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0])


def normalize(image, means, stds):
    """image (6, T, H, W) int16 -> float32 standardized, nodata -> 0."""
    m = means.reshape(-1, 1, 1, 1)
    s = stds.reshape(-1, 1, 1, 1)
    nodata = image == NODATA_VALUE
    out = (np.where(nodata, m, image) - m) / (s + 1e-6)
    return np.where(nodata, 0, out).astype(np.float32)


class ForestLossDataset(Dataset):
    """Returns {"image": (6, T, 224, 224) float32, "gt_mask": (224, 224) int64, "doys": (T,) int64 day of
    year of each date, "tile": tile id}."""

    def __init__(self, split, split_scheme, data_percentage=1.0, min_cc_size=10, d4_aug=False, norm="dataset",
                 crop=None, dates=None):
        self.samples = get_samples(split, split_scheme, data_percentage)
        # dates: indices of the dates to keep (0 before, 1-2 during, 3 after), e.g. (0, 3); None keeps all.
        # Normalization statistics are unchanged (computed over all dates).
        if dates is not None:
            self.samples = [dict(s, hls_paths=[s["hls_paths"][i] for i in dates], doys=[s["doys"][i] for i in dates])
                            for s in self.samples]
        # norm "dataset": training-split statistics (all models); "prithvi": Prithvi's pretraining ones
        self.means, self.stds = (band_stats(split_scheme, data_percentage) if norm == "dataset"
                                 else (PRITHVI_MEANS, PRITHVI_STDS))
        self.min_cc_size = min_cc_size
        # Random dihedral (D4) transform per sample: 0-3 quarter turns, then an optional horizontal
        # flip, applied identically to every date and the label. Training only.
        self.d4_aug = d4_aug
        self.crop = crop  # training only: one random crop x crop window per tile (after the D4 transform)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image = np.stack([load_hls(p) for p in sample["hls_paths"]], axis=1)  # (6, T, H, W)
        image = normalize(image, self.means, self.stds)
        gt_mask = load_label(sample["label_path"], self.min_cc_size)
        if self.d4_aug:
            # torch RNG: seeded per DataLoader worker, unlike numpy's global RNG.
            k = int(torch.randint(0, 4, (1,)))
            flip = bool(torch.randint(0, 2, (1,)))

            def d4(a):
                a = np.rot90(a, k, axes=(-2, -1))
                return np.ascontiguousarray(a[..., ::-1] if flip else a)

            image, gt_mask = d4(image), d4(gt_mask)
        if self.crop:
            i, j = (int(v) for v in torch.randint(0, TILE_SIZE - self.crop + 1, (2,)))
            image = np.ascontiguousarray(image[..., i:i + self.crop, j:j + self.crop])
            gt_mask = np.ascontiguousarray(gt_mask[..., i:i + self.crop, j:j + self.crop])
        return {"image": image, "gt_mask": gt_mask, "doys": np.array(sample["doys"], dtype=np.int64),
                "tile": sample["sample_id"]}
