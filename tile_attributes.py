"""Model-independent attributes of the validation and test tiles, for stratified error analysis (CPU).

artifacts/analysis/tile_attributes.csv, one row per tile:
  split, sample_id, region, cluster, lat, lon, pos_px, conf4_px      (split/tiles_<split>.csv)
  cloud_<date>      share of the tile's pixels flagged by HLS Fmask (cirrus, cloud, adjacent, shadow,
                    snow) or nodata on that date (before, during1, during2, after)
  cloud_mean, cloud_max
  doy_<date>        day of year of each date
  season            of the after date: "dry" or "wet". South of the equator dry = June-October
                    (day 152-304); north of it (Guiana Shield, Colombian Amazon) dry = December-March
                    (day >= 335 or <= 90). A coarse, documented approximation of the Amazon dry seasons.

  python tile_attributes.py [--workers 8]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

from forestloss import paths
from forestloss import protocol as P
from forestloss.data import NODATA_VALUE, _pad, fmask_to_contaminated, get_samples

DATES = ("before", "during1", "during2", "after")


def load_contaminated(path):
    """(224, 224) bool: Fmask bits 0-4 set (cirrus, cloud, adjacent, shadow, snow), or nodata."""
    with rasterio.open(path) as src:
        return fmask_to_contaminated(_pad(src.read(7), NODATA_VALUE)).astype(bool)


def tile_row(sample):
    cloud = [float(load_contaminated(p).mean()) for p in sample["hls_paths"]]
    return {"sample_id": sample["sample_id"], **{f"cloud_{d}": c for d, c in zip(DATES, cloud)},
            "cloud_mean": float(np.mean(cloud)), "cloud_max": float(np.max(cloud)),
            **{f"doy_{d}": int(v) for d, v in zip(DATES, sample["doys"])}}


def season(lat, doy):
    if lat < 0:
        return "dry" if 152 <= doy <= 304 else "wet"
    return "dry" if doy >= 335 or doy <= 90 else "wet"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", os.cpu_count() or 1)))
    args = p.parse_args()
    info = pd.read_csv(os.path.join(paths.SPLIT_DIR, f"tiles_{args.split}.csv"))
    rows = []
    for split in ("validation", "testing"):
        samples = get_samples(split, args.split, 1.0)
        with ProcessPoolExecutor(args.workers) as ex:
            rows += [dict(r, split=split) for r in tqdm(ex.map(tile_row, samples, chunksize=8), total=len(samples), desc=split)]
    t = pd.DataFrame(rows).merge(info.drop(columns="split"), on="sample_id")
    t["season"] = [season(la, d) for la, d in zip(t.lat, t.doy_after)]
    out = os.path.join(paths.ARTIFACTS_DIR, "analysis", "tile_attributes.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t.to_csv(out, index=False)
    print(t.groupby(["split", "season"]).size().to_string())
    print(t.groupby("split")[["cloud_mean", "cloud_max"]].describe().round(2).T.to_string())
    print(f"wrote {os.path.relpath(out, paths.REPO_ROOT)}")


if __name__ == "__main__":
    main()
