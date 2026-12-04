"""Validation and test report of the selected models (summary section 4); no GPU needed.

Per model (its selected setting, one run per seed) and split:
  - pooled Dice: micro Dice of the loss class over all tiles, averaged over seeds;
  - region-averaged Dice: micro Dice within each k-means region (split/tiles_<split>.csv, column
    `region`), averaged over regions (each region weighs the same), then over seeds;
  - per-region Dice, with each region's share of the split's loss pixels.
Pairwise gaps (A - B) of pooled and region-averaged Dice with a paired cluster bootstrap: whole spatial
clusters (column `cluster`) are resampled with replacement, the same clusters for both models; 95%
percentile CI and two-sided bootstrap p.

Cutoff (standard): each run's validation-tuned threshold (pr_curves.py writes its per-tile counts,
tile_counts_<split>_tuned.csv). --cutoff argmax uses the default threshold instead (trained models:
argmax; tile_counts_<split>.csv from evaluate.py / the baselines).

Input: selection.csv (select_runs.py, spectral_baseline.py, lightgbm_baseline.py) and per-tile counts.
Output:
  artifacts/tables/<split>/datapct-<p>/report_{summary,regions,gaps}.csv          (tuned cutoffs)
  artifacts/tables/<split>/datapct-<p>/report_{summary,regions,gaps}_argmax.csv   (--cutoff argmax)
  python report.py [--models prithvi_300m utae] [--cutoff argmax]
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd

from forestloss import protocol as P
from forestloss import paths, runs
from forestloss.selection import ORDER

SPLITS = ("validation", "testing")


def dice(s):  # (..., 3) tp, fp, fn
    return 2 * s[..., 0] / (2 * s[..., 0] + s[..., 1] + s[..., 2])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--models", nargs="+", default=None, choices=ORDER)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cutoff", choices=["tuned", "argmax"], default="tuned")
    args = p.parse_args()
    suffix = "_tuned" if args.cutoff == "tuned" else ""

    out_dir = paths.tables_dir(args.split, args.data_percentage)
    sel = pd.read_csv(os.path.join(out_dir, "selection.csv")).set_index("model")
    names = [m for m in ORDER if m in sel.index and (not args.models or m in args.models)]
    models = {sel.loc[m, "display_name"]: [os.path.join(paths.REPO_ROOT, d) for d in sel.loc[m, "run_dirs"].split()]
              for m in names}
    info = pd.read_csv(os.path.join(paths.SPLIT_DIR, f"tiles_{args.split}.csv")).set_index("sample_id")
    rng = np.random.default_rng(args.seed)
    summary, regional, gaps = [], [], []

    for split in SPLITS:
        counts = {name: [runs.read_tile_counts(os.path.join(d, f"tile_counts_{split}{suffix}.csv")) for d in dirs]
                  for name, dirs in models.items()}
        tiles = sorted(set.intersection(*(set(c) for cs in counts.values() for c in cs)))
        clusters = info.loc[tiles, "cluster"].to_numpy()
        regions = info.loc[tiles, "region"].to_numpy()
        uc, ci = np.unique(clusters, return_inverse=True)
        onehot = np.zeros((len(tiles), len(uc)))
        onehot[np.arange(len(tiles)), ci] = 1
        cl_region = pd.Series(regions).groupby(ci).agg(lambda r: r.mode().iloc[0]).to_numpy()
        ur = np.unique(regions)
        loss_share = info.loc[tiles].groupby("region").pos_px.sum() / info.loc[tiles, "pos_px"].sum()
        # per model: (seeds, clusters, 3)
        cc = {name: np.einsum("stk,tc->sck", np.array([[c[t] for t in tiles] for c in cs], float), onehot)
              for name, cs in counts.items()}

        def scores(x, w=None):
            """pooled and region-averaged Dice (mean over seeds); w: (B, clusters) bootstrap weights."""
            if w is None:
                w = np.ones((1, x.shape[1]))
            pooled = dice(np.einsum("bc,sck->bsk", w, x)).mean(1)
            per_reg = np.stack([dice(np.einsum("bc,sck->bsk", w[:, cl_region == r], x[:, cl_region == r]))
                                for r in ur], axis=-1)  # (B, seeds, regions)
            return pooled, np.nanmean(per_reg, axis=-1).mean(1), np.nanmean(per_reg, axis=1)

        w = rng.multinomial(len(uc), np.full(len(uc), 1 / len(uc)), size=args.n_boot).astype(float)
        boot = {name: scores(x, w) for name, x in cc.items()}
        for name, x in cc.items():
            pooled, reg_avg, per_reg = scores(x)
            summary.append({"split": split, "model": name, "tiles": len(tiles), "clusters": len(uc),
                            "pooled": pooled[0], "pooled_seed_sd": dice(x.sum(1)).std(ddof=1) if len(x) > 1 else np.nan,
                            "region_avg": reg_avg[0]})
            for r, v in zip(ur, per_reg[0]):
                regional.append({"split": split, "model": name, "region": int(r), "dice": v,
                                 "loss_share": loss_share.loc[r]})
        for a, b in itertools.combinations(models, 2):
            for metric, k in (("pooled", 0), ("region_avg", 1)):
                point = scores(cc[a])[k][0] - scores(cc[b])[k][0]
                d = boot[a][k] - boot[b][k]
                gaps.append({"split": split, "metric": metric, "A": a, "B": b, "gap": point,
                             "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                             "p": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))})

    s, r, g = pd.DataFrame(summary), pd.DataFrame(regional), pd.DataFrame(gaps)
    pd.set_option("display.width", 200)
    print("== Dice of the loss class per model (mean over seeds)")
    print(s.round(4).to_string(index=False))
    print("\n== per-region Dice (mean over seeds)")
    centers = info.groupby("region")[["lat", "lon"]].mean().round(1)
    piv = r.pivot_table(index="region", columns=["split", "model"], values="dice")
    piv.index = [f"R{i} ({centers.loc[i, 'lat']}, {centers.loc[i, 'lon']})" for i in piv.index]
    print(piv.round(3).to_string())
    print("\n== pairwise gaps A - B, cluster bootstrap 95% CI")
    print(g.round(4).to_string(index=False))
    for name, df in (("summary", s), ("regions", r), ("gaps", g)):
        df.to_csv(os.path.join(out_dir, f"report_{name}{'' if args.cutoff == 'tuned' else '_argmax'}.csv"), index=False)
    print(f"\nwrote {os.path.relpath(out_dir, paths.REPO_ROOT)}/report_{{summary,regions,gaps}}"
          f"{'' if args.cutoff == 'tuned' else '_argmax'}.csv ({args.cutoff} cutoffs)")


if __name__ == "__main__":
    main()
