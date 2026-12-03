"""Threshold-free comparison from the per-run score files of event_metrics.py (CPU, seconds).

Per model / baseline and split (means over seeds):
  pr_summary.csv   average precision (AP) of the loss class over pixels; Dice at the run's own threshold
                   (trained models: argmax) and at the best threshold of that split
  pr_regions.csv   AP per k-means region
  pr_matched.csv   at a common pixel precision (TARGETS): the threshold with the highest pixel recall
                   among those reaching that precision, its pixel recall, and the share of events of
                   each size touched (max score >= t) and >= 50% predicted (median score >= t)
Models sit at different precision / recall points at their default threshold; comparing them at the
same precision separates "finds less" from "is more cautious". Decide designs on validation.

  python pr_curves.py
"""
import argparse
import os

import numpy as np
import pandas as pd

from forestloss import protocol as P
from forestloss import events, paths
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    args = p.parse_args()

    out_dir = paths.tables_dir(args.split, args.data_percentage)
    sel = pd.read_csv(os.path.join(out_dir, "selection.csv"))
    sel = sel.sort_values("model", key=lambda m: m.map(ORDER.index))
    region = pd.read_csv(os.path.join(paths.SPLIT_DIR, f"tiles_{args.split}.csv")).set_index("sample_id").region
    summary, regional, matched = [], [], []
    for row in sel.itertuples():
        for run_dir in row.run_dirs.split():
            run_dir = os.path.join(paths.REPO_ROOT, run_dir)
            threshold = float(pd.read_json(os.path.join(run_dir, "run.json"), typ="series").get("threshold", 0.0))
            for split in SPLITS:
                z = np.load(os.path.join(run_dir, f"scores_{split}.npz"))
                hist, totals, edges = z["hist"].astype(np.int64), z["totals"], z["edges"]
                prec, rec, dice = curve(hist.sum(0), totals.sum(0))
                k0 = int(np.searchsorted(edges, threshold))
                base = {"model": row.display_name, "split": split}
                summary.append({**base, "AP": average_precision(prec, rec), "dice_default": dice[k0],
                                "precision_default": prec[k0], "recall_default": rec[k0],
                                "dice_best": dice.max(), "threshold_best": edges[int(np.argmax(dice))]})
                regs = region.loc[z["tiles"]].to_numpy()
                for r in np.unique(regs):
                    pr, rc, _ = curve(hist[regs == r].sum(0), totals[regs == r].sum(0))
                    regional.append({**base, "region": int(r), "AP": average_precision(pr, rc)})
                ev = pd.read_csv(os.path.join(run_dir, f"events_{split}.csv")).query("kind == 'event'")
                bins = events.size_bin(ev["size"].to_numpy())
                for target in TARGETS:
                    ok = np.flatnonzero(prec >= target)
                    if not len(ok):
                        continue
                    k = ok[np.argmax(rec[ok])]
                    t = edges[k]
                    m = {**base, "target_precision": target, "threshold": t, "pixel_precision": prec[k],
                         "pixel_recall": rec[k]}
                    for b, name in enumerate(events.BIN_NAMES):
                        e = ev[bins == b]
                        m[f"half_{name}"] = (e.median_score >= t).mean()
                        m[f"touched_{name}"] = (e.max_score >= t).mean()
                    matched.append(m)

    keys = ["split", "model"]
    s = pd.DataFrame(summary).groupby(keys, sort=False).mean(numeric_only=True).reset_index()
    r = pd.DataFrame(regional).groupby(keys + ["region"], sort=False).mean(numeric_only=True).reset_index()
    m = pd.DataFrame(matched).groupby(keys + ["target_precision"], sort=False).mean(numeric_only=True).reset_index()
    for name, df in (("summary", s), ("regions", r), ("matched", m)):
        df.to_csv(os.path.join(out_dir, f"pr_{name}.csv"), index=False)

    pd.set_option("display.width", 220)
    for split in SPLITS:
        print(f"\n== {split}: AP and Dice (default threshold / best threshold on this split)")
        print(s[s.split == split].drop(columns="split").round(3).to_string(index=False))
        print(f"\n== {split}: AP per region")
        rs = r[r.split == split]
        print(rs.pivot(index="model", columns="region", values="AP").reindex(rs.model.unique()).round(3).to_string())
        for target in TARGETS:
            ms = m[(m.split == split) & (m.target_precision == target)]
            cols = ["model", "pixel_precision", "pixel_recall"] + [f"half_{b}" for b in events.BIN_NAMES]
            print(f"\n== {split}: at pixel precision >= {target}: pixel recall and events >= 50% found, by size")
            print(ms[cols].round(3).to_string(index=False))
    print(f"\nwrote {os.path.relpath(out_dir, paths.REPO_ROOT)}/pr_{{summary,regions,matched}}.csv")


if __name__ == "__main__":
    main()
