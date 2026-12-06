"""Shared by the non-learned and per-pixel baselines (spectral_baseline.py, lightgbm_baseline.py):
a per-pixel score is turned into a loss mask by one threshold, tuned on validation.

Each tile is summarized by a histogram of its scores, separately for no-loss and loss pixels (ignored
pixels left out), so the pooled Dice of every candidate threshold, and each tile's counts at the chosen
one, follow without keeping the scores. Pixels without a score (NaN) are never called loss.
"""
import os

import numpy as np

from forestloss import paths, runs


def histogram(score, label, edges):
    """(2, len(edges)) counts of [no loss, loss] pixels with score in bin i (>= edges[i]), and the
    (no loss, loss) totals over all labelled pixels, scored or not."""
    keep = label >= 0
    totals = np.array([(label == 0).sum(), (label == 1).sum()], np.int64)
    scored = keep & ~np.isnan(score)
    bins = np.searchsorted(edges, np.clip(score[scored], edges[0], edges[-1]), side="right") - 1
    h = np.zeros((2, len(edges)), np.int64)
    np.add.at(h, (label[scored], bins), 1)
    return h, totals


def best_threshold(tiles):
    """tiles: {tile: (hist, totals)} -> (k, pooled Dice of each threshold edges[k], calling loss if >=)."""
    hist = sum(h for h, _ in tiles.values())
    totals = sum(t for _, t in tiles.values())
    fp, tp = hist[:, ::-1].cumsum(1)[:, ::-1]
    dice = 2 * tp / np.maximum(2 * tp + fp + (totals[1] - tp), 1)
    return int(np.argmax(dice)), dice


def counts_at(hist, totals, k):
    """tp, fp, fn, tn when pixels with score >= edges[k] are called loss."""
    fp, tp = hist[:, k:].sum(1)
    return int(tp), int(fp), int(totals[1] - tp), int(totals[0] - fp)


def run_dir(split_scheme, name, seed=None, data_percentage=1.0):
    """artifacts/baselines/<split>/<name>[/seed-<s>]; with less training data under datapct-<p>/."""
    sub = [] if data_percentage == 1.0 else [f"datapct-{data_percentage:g}"]
    base = os.path.join(paths.ARTIFACTS_DIR, "baselines", split_scheme, *sub, name)
    return base if seed is None else os.path.join(base, f"seed-{seed}")


def write_run(out_dir, per_split, k, edges, record):
    """Tile counts at threshold edges[k] for every split in per_split ({split: {tile: (hist, totals)}}),
    and run.json (record + threshold + pooled validation / test Dice). Returns the validation Dice."""
    os.makedirs(out_dir, exist_ok=True)
    pooled = {}
    for split, tiles in per_split.items():
        counts = {t: counts_at(h, tot, k) for t, (h, tot) in tiles.items()}
        runs.write_tile_counts(os.path.join(out_dir, f"tile_counts_{split}.csv"), counts)
        tp, fp, fn = (sum(c[i] for c in counts.values()) for i in range(3))
        pooled[split] = 2 * tp / max(2 * tp + fp + fn, 1)
    record = dict(record, threshold=float(edges[k]), final_validation_Dice_change=pooled["validation"],
                  test_Dice_change=pooled.get("testing"), status="finished")
    runs.write_json(os.path.join(out_dir, "run.json"), record)
    return pooled["validation"]


def selection_row(name, display, dirs, values):
    """A selection.csv row (report.py input) for a baseline with one run per seed."""
    return {"model": name, "display_name": display, "lr": None, "epochs": None,
            "val_mean": float(np.mean(values)), "val_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "val_seed_values": " ".join(f"{v:.6f}" for v in values),
            "run_dirs": " ".join(os.path.relpath(d, paths.REPO_ROOT) for d in dirs)}
