"""Event-level recall and precision by clearing size (forestloss/events.py), for every model and
baseline in selection.csv and every seed of its selected setting.

Per run: <run dir>/events_<validation|testing>.csv (one row per event / predicted component). Then
artifacts/tables/<split>/datapct-<p>/events_by_size.csv, per model, split and size bin (means over seeds):
  events, event_recall (event touched by the prediction), event_recall50 (>= 50% of its pixels
  predicted), pixel_recall (share of the bin's event pixels predicted);
  pred_components, precision (share of predicted components of that size touching an event).
Use validation for design decisions; test is computed for the final report.

  python event_metrics.py                       (trained models need a GPU; baselines run on CPU)
  python event_metrics.py --summary_only        (tables from existing per-run files)
  python -m sweep.cluster --time 4:00:00 event_metrics.py
"""
import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from forestloss import protocol as P
from forestloss import events, paths, pixels, runs, spectral
from forestloss.checkpoint import load_weights
from forestloss.data import ForestLossDataset, get_samples, load_label
from forestloss.models import MODELS, build_model, forward
from forestloss.selection import ORDER

SPLITS = ("validation", "testing")
COLUMNS = ["tile", "kind", "size", "overlap"]


def _spectral_rows(sample, name, threshold):
    d = spectral.drops(sample["hls_paths"])[name]
    pred = np.nan_to_num(d, nan=-np.inf) >= threshold
    return [(sample["sample_id"], *r) for r in events.tile_events(pred, load_label(sample["label_path"], P.MIN_CC_SIZE))]


def _lightgbm_rows(sample, threshold):
    prob = pixels._BOOSTER.predict(pixels.features(sample["hls_paths"]), num_threads=1).reshape(224, 224)
    return [(sample["sample_id"], *r)
            for r in events.tile_events(prob >= threshold, load_label(sample["label_path"], P.MIN_CC_SIZE))]


def baseline_rows(model, run_dir, split, args):
    record = runs.read_record(run_dir)
    samples = get_samples(split, args.split, 1.0)
    ctx = multiprocessing.get_context("spawn")
    if model in spectral.METHODS:
        fn, kw = partial(_spectral_rows, name=model, threshold=record["threshold"]), {}
    else:
        with open(os.path.join(run_dir, "model.txt")) as f:
            kw = dict(initializer=pixels.init_predictor, initargs=(f.read(),))
        fn = partial(_lightgbm_rows, threshold=record["threshold"])
    with ProcessPoolExecutor(args.workers, mp_context=ctx, **kw) as ex:
        out = list(tqdm(ex.map(fn, samples, chunksize=4), total=len(samples), desc=f"{model} {split}"))
    return [r for rows in out for r in rows]


@torch.no_grad()
def model_rows(model_name, run_dir, split, args, cache):
    record = runs.read_record(run_dir)
    if cache.get("run_dir") != run_dir:
        ckpt = os.path.join(runs.checkpoint_dir(args.split, args.data_percentage, model_name, record["lr"],
                                                record["epochs"], record["seed"]), "checkpoint_last.pth")
        cache.update(run_dir=run_dir, model=load_weights(build_model(model_name, pretrained=False), ckpt).to(args.device).eval())
    loader = DataLoader(ForestLossDataset(split, args.split, args.data_percentage, P.MIN_CC_SIZE),
                        batch_size=P.BATCH_SIZE, num_workers=4)
    rows = []
    for batch in tqdm(loader, desc=f"{model_name} seed {record['seed']} {split}"):
        pred = forward(cache["model"], batch["image"].float().to(args.device), batch).argmax(1).cpu().numpy() == 1
        for tile, p, gt in zip(batch["tile"], pred, batch["gt_mask"].numpy()):
            rows += [(tile, *r) for r in events.tile_events(p, gt)]
    return rows


def summarize(df):
    """One row per size bin: event and predicted-component statistics of one run and split."""
    ev, pr = df[df.kind == "event"], df[df.kind == "pred"]
    out = []
    for b, name in enumerate(events.BIN_NAMES):
        e = ev[events.size_bin(ev["size"]) == b]
        p = pr[events.size_bin(pr["size"]) == b]
        out.append({"size": name, "events": len(e), "event_recall": (e.overlap > 0).mean(),
                    "event_recall50": (e.overlap >= 0.5 * e["size"]).mean(),
                    "pixel_recall": e.overlap.sum() / max(e["size"].sum(), 1),
                    "pred_components": len(p), "precision": (p.overlap > 0).mean() if len(p) else np.nan})
    small = pr[pr["size"] < events.SIZE_BINS[0]]
    out.append({"size": f"<{events.SIZE_BINS[0]} (pred only)", "pred_components": len(small),
                "precision": (small.overlap > 0).mean() if len(small) else np.nan})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--models", nargs="+", default=None, choices=ORDER)
    p.add_argument("--summary_only", action="store_true")
    p.add_argument("--force", action="store_true", help="Recompute existing per-run files.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", os.cpu_count() or 1)))
    args = p.parse_args()

    out_dir = paths.tables_dir(args.split, args.data_percentage)
    sel = pd.read_csv(os.path.join(out_dir, "selection.csv"))
    sel = sel[sel.model.isin(args.models or ORDER)]
    table, cache = [], {}
    for row in sel.itertuples():
        for run_dir in row.run_dirs.split():
            run_dir = os.path.join(paths.REPO_ROOT, run_dir)
            for split in SPLITS:
                path = os.path.join(run_dir, f"events_{split}.csv")
                if not args.summary_only and (args.force or not os.path.exists(path)):
                    rows = (model_rows(row.model, run_dir, split, args, cache) if row.model in MODELS
                            else baseline_rows(row.model, run_dir, split, args))
                    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
                if os.path.exists(path):
                    for r in summarize(pd.read_csv(path)):
                        table.append({"model": row.display_name, "split": split, "run_dir": run_dir, **r})

    t = pd.DataFrame(table)
    t = t.groupby(["split", "model", "size"], sort=False).mean(numeric_only=True).reset_index()
    t.to_csv(os.path.join(out_dir, "events_by_size.csv"), index=False)
    pd.set_option("display.width", 200)
    for split in SPLITS:
        s = t[t.split == split]
        print(f"\n== {split}: event recall (>= 50% of the event's pixels predicted), by event size")
        print(s.pivot(index="model", columns="size", values="event_recall50")[list(events.BIN_NAMES)]
              .reindex(s.model.unique()).round(3).to_string())
        print(f"\n== {split}: precision of predicted components, by predicted size")
        print(s.pivot(index="model", columns="size", values="precision")
              [[f"<{events.SIZE_BINS[0]} (pred only)", *events.BIN_NAMES]].reindex(s.model.unique()).round(3).to_string())
    print(f"\nwrote {os.path.relpath(os.path.join(out_dir, 'events_by_size.csv'), paths.REPO_ROOT)}")


if __name__ == "__main__":
    main()
