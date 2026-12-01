"""Non-learned spectral baselines: vegetation-index drop between the before date and later dates.

NBR = (NIR - SWIR2) / (NIR + SWIR2), NDVI = (NIR - Red) / (NIR + Red), from the raw HLS reflectance
(bands: blue, green, red, NIR, SWIR1, SWIR2, Fmask). A pixel is called loss when its index drop
(before minus later) is at least a threshold, tuned on validation (spectral_baseline.py).

  dnbr / dndvi              drop from before to after
  dnbr_multi / dndvi_multi  largest drop from before to any clear later date (during, during, after)

Only clear pixels count: Fmask bits 0-4 (cirrus, cloud, adjacent, shadow, snow) or nodata on the before
date, or on every later date used, leave the pixel without a score, i.e. predicted no loss.
"""
import numpy as np
import rasterio

from forestloss.data import NODATA_VALUE, _pad, fmask_to_contaminated, load_label

RED, NIR, SWIR2, FMASK = 2, 3, 5, 6  # 0-based band indices in the HLS files
METHODS = {  # name: (display name, second band of the index, post dates: "after" or "all")
    "dnbr": ("dNBR", SWIR2, "after"),
    "dndvi": ("dNDVI", RED, "after"),
    "dnbr_multi": ("dNBR (max drop)", SWIR2, "all"),
    "dndvi_multi": ("dNDVI (max drop)", RED, "all"),
}
# Candidate thresholds: histogram bin edges of the drop (index differences lie in [-2, 2]).
EDGES = np.round(np.arange(-2.0, 2.0 + 1e-9, 0.001), 3)


def _read(path):
    with rasterio.open(path) as src:
        return _pad(src.read(), NODATA_VALUE)  # (7, 224, 224)


def _index(img, band):
    nir, other = img[NIR].astype(np.float64), img[band].astype(np.float64)
    total = nir + other
    bad = fmask_to_contaminated(img[FMASK]).astype(bool) | (img[NIR] == NODATA_VALUE) | \
        (img[band] == NODATA_VALUE) | (total <= 0)
    return np.where(bad, np.nan, (nir - other) / np.where(total > 0, total, 1))


def drops(hls_paths):
    """{method: (224, 224) index drop, NaN where the pixel cannot be scored}."""
    imgs = [_read(p) for p in hls_paths]  # before, during, during, after
    out = {}
    for name, (_, band, post) in METHODS.items():
        idx = [_index(img, band) for img in imgs]
        later = idx[-1:] if post == "after" else idx[1:]
        with np.errstate(all="ignore"):
            d = np.stack([idx[0] - x for x in later])
            out[name] = np.where(np.isnan(d).all(0), np.nan, np.nan_to_num(d, nan=-np.inf).max(0))
    return out


def tile_histograms(sample, min_cc_size):
    """Per method: (2, len(EDGES)) pixel counts of [no loss, loss] whose drop falls in bin i (>= EDGES[i]);
    unscored pixels are left out. Also (no-loss, loss) totals over the labelled pixels."""
    label = load_label(sample["label_path"], min_cc_size)
    keep = label >= 0
    totals = np.array([(label == 0).sum(), (label == 1).sum()], np.int64)
    hists = {}
    for name, d in drops(sample["hls_paths"]).items():
        h = np.zeros((2, len(EDGES)), np.int64)
        scored = keep & ~np.isnan(d)
        bins = np.searchsorted(EDGES, np.clip(d[scored], EDGES[0], EDGES[-1]), side="right") - 1
        np.add.at(h, (label[scored], bins), 1)
        hists[name] = h
    return hists, totals


def counts_at(hist, totals, k):
    """tp, fp, fn, tn when pixels with drop >= EDGES[k] are called loss."""
    fp, tp = hist[:, k:].sum(1)
    return int(tp), int(fp), int(totals[1] - tp), int(totals[0] - fp)
