"""Validation and test report of the selected models (summary section 4); no GPU needed.

Per model (its selected setting, one run per seed) and split, mean and standard deviation over seeds of:
  - pooled Dice: micro Dice of the loss class over all tiles;
  - region-averaged Dice: micro Dice within each k-means region (split/tiles_<split>.csv, column
    `region`, per tile), averaged over regions (each region weighs the same);
  - per-region Dice, with each region's share of the split's loss pixels.
Uncertainty is the spread over the training seeds (no bootstrap).

Cutoff (standard): each run's validation-tuned threshold (pr_curves.py writes its per-tile counts,
tile_counts_<split>_tuned.csv). --cutoff argmax uses the default threshold instead (trained models:
argmax; tile_counts_<split>.csv from evaluate.py / the baselines).

Input: selection.csv (select_runs.py, spectral_baseline.py, lightgbm_baseline.py) and per-tile counts.
Output:
  artifacts/tables/<split>/datapct-<p>/report_{summary,regions}.csv          (tuned cutoffs)
  artifacts/tables/<split>/datapct-<p>/report_{summary,regions}_argmax.csv   (--cutoff argmax)
  python report.py [--models prithvi_300m utae] [--cutoff argmax]
"""
import argparse
import os

import numpy as np
import pandas as pd

from forestloss import paths, runs
from forestloss import protocol as P
from forestloss.selection import ORDER

SPLITS = ("validation", "testing")


def dice(s):  # (..., 3) tp, fp, fn
    return 2 * s[..., 0] / np.maximum(2 * s[..., 0] + s[..., 1] + s[..., 2], 1)


def sd(v):
    return float(np.std(v, ddof=1)) if len(v) > 1 else np.nan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--models", nargs="+", default=None, choices=ORDER)
    p.add_argument("--cutoff", choices=["tuned", "argmax"], default="tuned")
    args = p.parse_args()
    suffix = "_tuned" if args.cutoff == "tuned" else ""
    tag = "" if args.cutoff == "tuned" else "_argmax"

    out_dir = paths.tables_dir(args.split, args.data_percentage)
    sel = pd.read_csv(os.path.join(out_dir, "selection.csv")).set_index("model")
    names = [m for m in ORDER if m in sel.index and (not args.models or m in args.models)]
    models = {sel.loc[m, "display_name"]: [os.path.join(paths.REPO_ROOT, d) for d in sel.loc[m, "run_dirs"].split()]
              for m in names}
    info = pd.read_csv(os.path.join(paths.SPLIT_DIR, f"tiles_{args.split}.csv")).set_index("sample_id")
    summary, regional = [], []

    for split in SPLITS:
        counts = {name: [runs.read_tile_counts(os.path.join(d, f"tile_counts_{split}{suffix}.csv")) for d in dirs]
                  for name, dirs in models.items()}
        tiles = sorted(set.intersection(*(set(c) for cs in counts.values() for c in cs)))
        regions = info.loc[tiles, "region"].to_numpy()
        ur = np.unique(regions)
        loss_share = info.loc[tiles].groupby("region").pos_px.sum() / info.loc[tiles, "pos_px"].sum()
        for name, cs in counts.items():
            x = np.array([[c[t] for t in tiles] for c in cs], float)  # (seeds, tiles, 3)
            pooled = dice(x.sum(1))  # (seeds,)
            per_reg = np.stack([dice(x[:, regions == r].sum(1)) for r in ur], axis=-1)  # (seeds, regions)
            reg_avg = per_reg.mean(1)
            summary.append({"split": split, "model": name, "tiles": len(tiles), "seeds": len(cs),
                            "pooled": pooled.mean(), "pooled_seed_sd": sd(pooled),
                            "region_avg": reg_avg.mean(), "region_avg_seed_sd": sd(reg_avg)})
            for i, r in enumerate(ur):
                regional.append({"split": split, "model": name, "region": int(r), "dice": per_reg[:, i].mean(),
                                 "dice_seed_sd": sd(per_reg[:, i]), "loss_share": loss_share.loc[r]})

    s, r = pd.DataFrame(summary), pd.DataFrame(regional)
    pd.set_option("display.width", 200)
    print("== Dice of the loss class per model (mean and sd over seeds)")
    print(s.round(4).to_string(index=False))
    print("\n== per-region Dice (mean over seeds)")
    centers = info.groupby("region")[["lat", "lon"]].mean().round(1)
    piv = r.pivot_table(index="region", columns=["split", "model"], values="dice")
    piv.index = [f"R{i} ({centers.loc[i, 'lat']}, {centers.loc[i, 'lon']})" for i in piv.index]
    print(piv.round(3).to_string())
    for name, df in (("summary", s), ("regions", r)):
        df.to_csv(os.path.join(out_dir, f"report_{name}{tag}.csv"), index=False)
    stale = os.path.join(out_dir, f"report_gaps{tag}.csv")  # from the former cluster bootstrap
    if os.path.exists(stale):
        os.remove(stale)
    print(f"\nwrote {os.path.relpath(out_dir, paths.REPO_ROOT)}/report_{{summary,regions}}{tag}.csv ({args.cutoff} cutoffs)")


if __name__ == "__main__":
    main()
