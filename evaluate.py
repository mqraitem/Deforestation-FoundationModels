"""Evaluate each model's selected setting (selection.csv, from select_runs.py) once on test.

For every seed of the selected setting: per-tile TP / FP / FN / TN of the loss class on validation and
test, written to <run dir>/tile_counts_<validation|testing>.csv (input to report.py), and the pooled
test metrics, added to <run dir>/run.json as test_*. Needs a GPU.

  python evaluate.py [--models utae unet3d]
"""
import argparse
import os

import pandas as pd
import torch
from torch.utils.data import DataLoader

from forestloss import protocol as P
from forestloss import paths, runs
from forestloss.checkpoint import load_weights
from forestloss.data import ForestLossDataset
from forestloss.metrics import evaluate
from forestloss.models import MODELS, build_model

torch.set_num_threads(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--models", nargs="+", default=None, choices=list(MODELS))
    p.add_argument("--force", action="store_true", help="Recompute existing tile counts.")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    sel = pd.read_csv(os.path.join(paths.tables_dir(args.split, args.data_percentage), "selection.csv"))
    sel = sel[sel.model.isin(MODELS)]  # trained models only (not the spectral baselines)
    if args.models:
        sel = sel[sel.model.isin(args.models)]
    for row in sel.itertuples():
        for run_dir in row.run_dirs.split():
            run_dir = os.path.join(paths.REPO_ROOT, run_dir)
            record = runs.read_record(run_dir)
            ckpt = os.path.join(runs.checkpoint_dir(args.split, args.data_percentage, row.model, record["lr"],
                                                    record["epochs"], record["seed"]), "checkpoint_last.pth")
            model = None
            for split in ("validation", "testing"):
                out = os.path.join(run_dir, f"tile_counts_{split}.csv")
                if os.path.exists(out) and not args.force:
                    print(f"exists: {out}")
                    continue
                if model is None:
                    model = load_weights(build_model(row.model, pretrained=False), ckpt).to(args.device)
                dataset = ForestLossDataset(split, args.split, args.data_percentage, P.MIN_CC_SIZE,
                                            norm=MODELS[row.model].get("norm", "dataset"))
                metrics, per_tile = evaluate(DataLoader(dataset, batch_size=P.BATCH_SIZE, num_workers=4),
                                             model, args.device)
                runs.write_tile_counts(out, per_tile)
                prefix = "test" if split == "testing" else "eval_validation"
                record.update({f"{prefix}_{k}": v for k, v in metrics.items()})
                print(f"{row.display_name} seed {record['seed']} {split}: Dice_change {metrics['Dice_change']:.4f} "
                      f"({len(per_tile)} tiles) -> {os.path.relpath(out, paths.REPO_ROOT)}")
            record.pop("run_dir", None)
            runs.write_json(os.path.join(run_dir, "run.json"), record)


if __name__ == "__main__":
    main()
