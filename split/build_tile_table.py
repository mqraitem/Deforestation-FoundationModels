"""Per-tile table the split is built from: split/tiles.csv.

Columns: sample_id, grid row r / column c (tiles sit on a 0.0604-degree grid, ~6.7 km per cell), lon / lat
of the chip centre, pos_px (loss pixels after dropping components < 10 px), conf4_px (those with alert
confidence 4), crs.

Rows are written in the order of the existing split/tiles.csv when there is one: split/make_split.py
depends on row order (cluster ids, k-means initialization), and the committed order is the one that
produced split/nrt_spatial_gap3_v2.json. Without an existing file, rows are sorted by sample_id.

  python split/build_tile_table.py [--check]   # --check: recompute and compare with the committed table
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forestloss.data import discover_samples, ignore_small_components  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def tile_row(sample):
    with rasterio.open(sample["label_path"]) as src:
        loss, conf = src.read(1), src.read(2)
        b = src.bounds
        lon, lat = transform(src.crs, "EPSG:4326", [(b.left + b.right) / 2], [(b.bottom + b.top) / 2])
        crs = str(src.crs)
    pos = ignore_small_components(loss > 0, 10) == 1
    r, c = (int(x[1:]) for x in sample["sample_id"].split("_"))
    return dict(sample_id=sample["sample_id"], r=r, c=c, lon=lon[0], lat=lat[0], pos_px=int(pos.sum()),
                conf4_px=int(((conf == 4) & pos).sum()), crs=crs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="Compare with split/tiles.csv instead of writing it.")
    args = p.parse_args()
    path = os.path.join(HERE, "tiles.csv")
    new = pd.DataFrame([tile_row(s) for s in tqdm(discover_samples())]).set_index("sample_id")
    if os.path.exists(path):
        old = pd.read_csv(path).set_index("sample_id")
        if set(old.index) != set(new.index):
            raise SystemExit(f"tile sets differ: {len(set(old.index) ^ set(new.index))} tiles")
        new = new.loc[old.index]
        if args.check:
            same = all(np.allclose(old[c], new[c]) if old[c].dtype.kind == "f" else (old[c] == new[c]).all()
                       for c in old.columns)
            print(f"{len(new)} tiles; identical to {path}: {same}")
            return
    else:
        new = new.sort_index()
    new.reset_index().to_csv(path, index=False)
    print(f"wrote {path} ({len(new)} tiles)")


if __name__ == "__main__":
    main()
