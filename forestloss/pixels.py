"""Per-pixel features for the LightGBM baseline (lightgbm_baseline.py): no spatial context.

Per date (before, during, during, after): the 6 HLS reflectances (scaled to 0-1) and NDVI, NBR, NDMI
(9 values); then each later date minus before (27 values): 63 features. A cloudy / shadowed / snowy /
nodata date (Fmask bits 0-4) is missing (NaN) for that pixel; LightGBM handles missing values itself.
"""
import numpy as np

from forestloss.data import NODATA_VALUE, fmask_to_contaminated, load_label
from forestloss.spectral import read_hls

METHODS = {"lightgbm": "LightGBM (per pixel)", "lightgbm_ba": "LightGBM (per pixel, before/after only)"}
BLUE, GREEN, RED, NIR, SWIR1, SWIR2, FMASK = range(7)
DATES = ("before", "during1", "during2", "after")
METHOD_DATES = {"lightgbm": (0, 1, 2, 3), "lightgbm_ba": (0, 3)}  # date ablation: before and after only (27 features)
PER_DATE = ("blue", "green", "red", "nir", "swir1", "swir2", "ndvi", "nbr", "ndmi")


def feature_names(dates=(0, 1, 2, 3)):
    names = [DATES[i] for i in dates]
    return [f"{d}_{f}" for d in names for f in PER_DATE] + [f"{d}-before_{f}" for d in names[1:] for f in PER_DATE]


FEATURE_NAMES = feature_names()


def method_samples(method, samples):
    """samples with hls_paths reduced to the dates `method` uses."""
    dates = METHOD_DATES[method]
    return [dict(s, hls_paths=[s["hls_paths"][i] for i in dates]) for s in samples]
EDGES = np.round(np.arange(0.0, 1.0 + 1e-9, 0.001), 3)  # candidate probability thresholds


def _nd(a, b):
    """Normalized difference; missing where a band is negative (atmospheric over-correction) or a + b == 0,
    which would give values outside [-1, 1]."""
    with np.errstate(all="ignore"):
        r = (a - b) / (a + b)
    return np.where(np.isfinite(r) & (a >= 0) & (b >= 0), r, np.nan)


def features(hls_paths):
    """(224 * 224, 63) float32."""
    dates = []
    for path in hls_paths:
        img = read_hls(path)
        bad = fmask_to_contaminated(img[FMASK]).astype(bool) | (img[:6] == NODATA_VALUE).any(0)
        refl = np.where(bad, np.nan, img[:6] / 10000.0)
        dates.append(np.concatenate([refl, np.stack([_nd(refl[NIR], refl[RED]), _nd(refl[NIR], refl[SWIR2]),
                                                     _nd(refl[NIR], refl[SWIR1])])]))
    f = np.concatenate(dates + [d - dates[0] for d in dates[1:]])
    f[~np.isfinite(f)] = np.nan
    return f.reshape(len(f), -1).T.astype(np.float32)


def sample_pixels(sample, n_per_class, seed, min_cc_size):
    """Up to n_per_class random no-loss and loss pixels of one tile: (X, y)."""
    label = load_label(sample["label_path"], min_cc_size).ravel()
    rng = np.random.default_rng([seed, int(sample["sample_id"][1:4]), int(sample["sample_id"][6:9])])
    idx = np.concatenate([rng.permutation(np.flatnonzero(label == c))[:n_per_class] for c in (0, 1)])
    return features(sample["hls_paths"])[idx], label[idx]


# Prediction in worker processes: each holds the booster (set once by init_predictor).
_BOOSTER = None


def init_predictor(model_str):
    global _BOOSTER
    import lightgbm as lgb
    _BOOSTER = lgb.Booster(model_str=model_str)


def tile_histogram(sample, min_cc_size):
    """(histogram, totals) of the tile's predicted loss probabilities (forestloss/baselines.py)."""
    from forestloss.baselines import histogram
    prob = _BOOSTER.predict(features(sample["hls_paths"]), num_threads=1).reshape(224, 224)
    return histogram(prob, load_label(sample["label_path"], min_cc_size), EDGES)
