"""Spectral baselines (forestloss/spectral.py): tune one threshold per method on validation, then
apply it once to test. CPU only.

The threshold is the bin edge with the best pooled validation Dice of the loss class (same metric and
ignored pixels as the trained models). Writes, per method,
  artifacts/spectral/<split>/<method>/run.json                        threshold and validation Dice
  artifacts/spectral/<split>/<method>/tile_counts_<validation|testing>.csv   input to report.py
and adds the methods to selection.csv, so report.py compares them with the models.

  python spectral_baseline.py [--workers 8]
  python -m sweep.cluster --cpu --time 4:00:00 spectral_baseline.py     (as a cluster CPU job)
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from tqdm import tqdm

from forestloss import protocol as P
from forestloss import paths, runs, selection, spectral
from forestloss.data import get_samples


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0,
                   help="Only picks the tables directory: the baselines use no training data.")
    p.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", os.cpu_count() or 1)))
    args = p.parse_args()

    per_split = {}
    for split in ("validation", "testing"):
        samples = get_samples(split, args.split, 1.0)
        with ProcessPoolExecutor(args.workers) as pool:
            out = list(tqdm(pool.map(partial(spectral.tile_histograms, min_cc_size=P.MIN_CC_SIZE), samples,
                                     chunksize=4), total=len(samples), desc=split))
        per_split[split] = {s["sample_id"]: o for s, o in zip(samples, out)}

    rows = []
    for name, (display, _, _) in spectral.METHODS.items():
        val = per_split["validation"]
        hist = sum(h[name] for h, _ in val.values())
        totals = sum(t for _, t in val.values())
        fp, tp = hist[:, ::-1].cumsum(1)[:, ::-1]  # called loss if drop >= EDGES[k]
        dice = 2 * tp / np.maximum(2 * tp + fp + (totals[1] - tp), 1)
        k = int(np.argmax(dice))
        out_dir = os.path.join(paths.ARTIFACTS_DIR, "spectral", args.split, name)
        os.makedirs(out_dir, exist_ok=True)
        for split, tiles in per_split.items():
            runs.write_tile_counts(os.path.join(out_dir, f"tile_counts_{split}.csv"),
                                   {t: spectral.counts_at(h[name], tot, k) for t, (h, tot) in tiles.items()})
        test = [spectral.counts_at(h[name], tot, k) for h, tot in per_split["testing"].values()]
        tp_t, fp_t, fn_t = (sum(c[i] for c in test) for i in range(3))
        record = {"model": name, "display_name": display, "split_scheme": args.split,
                  "threshold": float(spectral.EDGES[k]), "final_validation_Dice_change": float(dice[k]),
                  "test_Dice_change": 2 * tp_t / max(2 * tp_t + fp_t + fn_t, 1), "status": "finished"}
        runs.write_json(os.path.join(out_dir, "run.json"), record)
        print(f"{display:18s} threshold {record['threshold']:+.3f}: validation Dice {dice[k]:.4f}, "
              f"test Dice {record['test_Dice_change']:.4f}")
        rows.append({"model": name, "display_name": display, "lr": None, "epochs": None,
                     "val_mean": float(dice[k]), "val_sd": 0.0, "val_seed_values": f"{dice[k]:.6f}",
                     "run_dirs": os.path.relpath(out_dir, paths.REPO_ROOT)})

    out = paths.tables_dir(args.split, args.data_percentage)
    os.makedirs(out, exist_ok=True)
    selection.update_table(os.path.join(out, "selection.csv"), rows)


if __name__ == "__main__":
    main()
