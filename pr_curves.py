"""Validation-tuned cutoffs and threshold-free comparison, from the per-run score files of
event_metrics.py (CPU, seconds).

Standard cutoff (all models and baselines): for each run, the threshold with the best pooled
validation Dice of the loss class. It is chosen on validation only and then applied to test.
Per selected run (selection.csv) this writes
  <run dir>/cutoff.json                       the validation-tuned threshold and its validation Dice
  <run dir>/tile_counts_<split>_tuned.csv     per-tile counts at that threshold (report.py input)
and, per model / baseline and split (means over seeds):
  pr_summary.csv   AP of the loss class over pixels; Dice / precision / recall at the default threshold
                   (trained models: argmax) and at the validation-tuned one (dice_tuned; on test this is
                   the reported number)
  pr_regions.csv   AP per k-means region
  pr_matched.csv   at a common pixel precision (TARGETS): the threshold with the highest pixel recall
                   among those reaching it, its pixel recall, and the share of events of each size
                   touched (max score >= t) and >= 50% predicted (median score >= t); `reached` = share of
                   seeds that reach the target precision at all (others are left out of the means)

  python pr_curves.py
  python pr_curves.py --run_dirs 'artifacts/runs/<split>/datapct-1/prithvi_300m_focal/*'   (screens:
      validation only, per model / lr / epochs, mean over seeds; needs event_metrics.py --run_dirs first)
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from forestloss import protocol as P
from forestloss import baselines, events, paths, runs
from forestloss.selection import ORDER

SPLITS = ("validation", "testing")
TARGETS = (0.4, 0.5, 0.6, 0.7)


def curve(hist, totals):
    """Precision, recall and Dice of calling loss at score >= edges[k], for every k."""
    fp, tp = hist[:, ::-1].cumsum(1)[:, ::-1].astype(np.float64)
    pos = float(totals[1])
    precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), 1.0)
    return precision, tp / pos, 2 * tp / (tp + fp + pos)


def average_precision(precision, recall):
    """Step-wise AP: sum over thresholds (high to low) of recall gained x precision."""
    r = np.append(recall, 0.0)
    return float(np.sum((r[:-1] - r[1:]) * precision))


def load(run_dir, split):
    z = np.load(os.path.join(run_dir, f"scores_{split}.npz"))
    return z["tiles"], z["hist"].astype(np.int64), z["totals"], z["edges"]


def default_threshold(run_dir):
    return float(runs.read_record(run_dir).get("threshold", 0.0))  # trained models: 0 = argmax


def tuned_index(run_dir):
    """Index of the validation-tuned threshold (best pooled validation Dice)."""
    _, hist, totals, _ = load(run_dir, "validation")
    return int(np.argmax(curve(hist.sum(0), totals.sum(0))[2]))


def split_stats(run_dir, split, k_tuned):
    tiles, hist, totals, edges = load(run_dir, split)
    prec, rec, dice = curve(hist.sum(0), totals.sum(0))
    k0 = int(np.searchsorted(edges, default_threshold(run_dir)))
    return {"AP": average_precision(prec, rec), "dice_default": dice[k0], "precision_default": prec[k0],
            "recall_default": rec[k0], "dice_tuned": dice[k_tuned], "precision_tuned": prec[k_tuned],
            "recall_tuned": rec[k_tuned], "threshold_tuned": edges[k_tuned]}, (tiles, hist, totals, edges, prec, rec)


def compare_runs(patterns):
    """Validation-only table of any runs, per (model, lr, epochs), mean over seeds."""
    rows = []
    for run_dir in sorted({d for g in patterns for d in glob.glob(g)}):
        if not os.path.exists(os.path.join(run_dir, "scores_validation.npz")):
            continue
        rec = runs.read_record(run_dir)
        stats, _ = split_stats(run_dir, "validation", tuned_index(run_dir))
        rows.append({"model": rec["display_name"], "lr": rec["lr"], "epochs": rec["epochs"], "seed": rec["seed"], **stats})
    t = pd.DataFrame(rows)
    g = t.groupby(["model", "lr", "epochs"], sort=False)
    out = g[["AP", "dice_default", "dice_tuned", "precision_tuned", "recall_tuned"]].mean()
    out.insert(0, "seeds", g.seed.count())
    out["dice_tuned_sd"] = g.dice_tuned.std()
    pd.set_option("display.width", 200)
    print("== validation (means over seeds): AP, Dice at the default threshold and at the validation-tuned one")
    print(out.round(4).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--run_dirs", nargs="+", default=None, help="Glob(s) of run folders: validation-only comparison.")
    args = p.parse_args()
    if args.run_dirs:
        return compare_runs(args.run_dirs)

    out_dir = paths.tables_dir(args.split, args.data_percentage)
    sel = pd.read_csv(os.path.join(out_dir, "selection.csv"))
    sel = sel.sort_values("model", key=lambda m: m.map(ORDER.index))
    region = pd.read_csv(os.path.join(paths.SPLIT_DIR, f"tiles_{args.split}.csv")).set_index("sample_id").region
    summary, regional, matched = [], [], []
    for row in sel.itertuples():
        for run_dir in row.run_dirs.split():
            run_dir = os.path.join(paths.REPO_ROOT, run_dir)
            k_tuned = tuned_index(run_dir)
            for split in SPLITS:
                stats, (tiles, hist, totals, edges, prec, rec) = split_stats(run_dir, split, k_tuned)
                if split == "validation":
                    with open(os.path.join(run_dir, "cutoff.json"), "w") as f:
                        json.dump({"threshold": float(edges[k_tuned]), "validation_dice": float(stats["dice_tuned"]),
                                   "rule": "best pooled validation Dice"}, f, indent=1)
                runs.write_tile_counts(os.path.join(run_dir, f"tile_counts_{split}_tuned.csv"),
                                       {t: baselines.counts_at(h, tot, k_tuned) for t, h, tot in zip(tiles, hist, totals)})
                base = {"model": row.display_name, "split": split}
                summary.append({**base, **stats})
                regs = region.loc[tiles].to_numpy()
                for r in np.unique(regs):
                    pr, rc, _ = curve(hist[regs == r].sum(0), totals[regs == r].sum(0))
                    regional.append({**base, "region": int(r), "AP": average_precision(pr, rc)})
                ev = pd.read_csv(os.path.join(run_dir, f"events_{split}.csv")).query("kind == 'event'")
                bins = events.size_bin(ev["size"].to_numpy())
                n_pred = hist.sum(0).sum(0)[::-1].cumsum()[::-1]  # pixels called loss at each threshold
                for target in TARGETS:
                    # only thresholds that call something loss (empty ranges have precision 1 by convention)
                    ok = np.flatnonzero((prec >= target) & (n_pred > 0))
                    if not len(ok):  # target precision never reached by this run
                        matched.append({**base, "target_precision": target, "reached": 0.0})
                        continue
                    k = ok[np.argmax(rec[ok])]
                    m = {**base, "target_precision": target, "reached": 1.0, "threshold": edges[k],
                         "pixel_precision": prec[k], "pixel_recall": rec[k]}
                    for b, name in enumerate(events.BIN_NAMES):
                        e = ev[bins == b]
                        m[f"half_{name}"] = (e.median_score >= edges[k]).mean()
                        m[f"touched_{name}"] = (e.max_score >= edges[k]).mean()
                    matched.append(m)

    keys = ["split", "model"]
    s = pd.DataFrame(summary).groupby(keys, sort=False).mean(numeric_only=True).reset_index()
    r = pd.DataFrame(regional).groupby(keys + ["region"], sort=False).mean(numeric_only=True).reset_index()
    m = pd.DataFrame(matched).groupby(keys + ["target_precision"], sort=False).mean(numeric_only=True).reset_index()
    for name, df in (("summary", s), ("regions", r), ("matched", m)):
        df.to_csv(os.path.join(out_dir, f"pr_{name}.csv"), index=False)

    pd.set_option("display.width", 220)
    for split in SPLITS:
        print(f"\n== {split}: AP; Dice at the default threshold and at the validation-tuned one")
        print(s[s.split == split].drop(columns="split").round(3).to_string(index=False))
        print(f"\n== {split}: AP per region")
        rs = r[r.split == split]
        print(rs.pivot(index="model", columns="region", values="AP").reindex(rs.model.unique()).round(3).to_string())
        for target in TARGETS:
            ms = m[(m.split == split) & (m.target_precision == target)]
            cols = ["model", "reached", "pixel_precision", "pixel_recall"] + [f"half_{b}" for b in events.BIN_NAMES]
            print(f"\n== {split}: at pixel precision >= {target}: pixel recall and events >= 50% found, by size")
            print(ms[cols].round(3).to_string(index=False))
    print(f"\nwrote {os.path.relpath(out_dir, paths.REPO_ROOT)}/pr_{{summary,regions,matched}}.csv, "
          "and cutoff.json + tile_counts_<split>_tuned.csv per selected run")


if __name__ == "__main__":
    main()
