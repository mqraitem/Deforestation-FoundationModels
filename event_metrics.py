"""Event-level recall and precision by clearing size (forestloss/events.py), for every model and
baseline in selection.csv and every seed of its selected setting.

Per run and split (validation / testing), from each pixel's loss score (trained models: logit of loss
minus logit of no loss, so threshold 0 = argmax; baselines: their score and validation threshold):
  <run dir>/events_<split>.csv   one row per event / predicted component at the run's default threshold,
                                 with each event's max and median score (for other thresholds, pr_curves.py)
  <run dir>/scores_<split>.npz   per tile, histogram of the scores of no-loss and loss pixels
and the table at those default thresholds, events_by_size_default.csv (argmax for trained models).

The reported table is at each run's validation-tuned cutoff (the standard operating point), computed on
CPU with --tuned from the saved score maps (save_maps.py) and cutoff.json (pr_curves.py):
  <run dir>/events_<split>_tuned.csv
  artifacts/tables/<split>/datapct-<p>/events_by_size.csv, per model, split and size bin (means over seeds):
  events, event_recall (event touched by the prediction), event_recall50 (>= 50% of its pixels
  predicted), pixel_recall (share of the bin's event pixels predicted);
  pred_components, precision (share of predicted components of that size touching an event).
Use validation for design decisions; test is computed for the final report.

  python event_metrics.py                       (trained models need a GPU; baselines run on CPU)
  python event_metrics.py --tuned               (CPU, after save_maps.py and pr_curves.py)
  python event_metrics.py --summary_only        (default-threshold table from existing per-run files)
  python event_metrics.py --run_dirs 'artifacts/runs/<split>/datapct-1/prithvi_300m_focal/*' --splits validation
                                                (any runs, e.g. screens; per-run files only, for pr_curves.py --run_dirs)
  python -m sweep.cluster --time 4:00:00 event_metrics.py
"""
import argparse
import glob
import json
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
from forestloss.models import MODELS, build_model, data_kwargs, forward
from forestloss.selection import ORDER

SPLITS = ("validation", "testing")
COLUMNS = ["tile", "kind", "size", "overlap", "max_score", "median_score"]
LOGIT_EDGES = np.round(np.arange(-20.0, 20.0 + 1e-9, 0.01), 2)  # score bins of the trained models


def _spectral_tile(sample, name, threshold):
    d = spectral.drops(sample["hls_paths"])[name]
    return sample["sample_id"], *events.tile_summary(d, load_label(sample["label_path"], P.MIN_CC_SIZE),
                                                     spectral.EDGES, threshold)


def _lightgbm_tile(sample, threshold):
    prob = pixels._BOOSTER.predict(pixels.features(sample["hls_paths"]), num_threads=1).reshape(224, 224)
    return sample["sample_id"], *events.tile_summary(prob, load_label(sample["label_path"], P.MIN_CC_SIZE),
                                                     pixels.EDGES, threshold)


def baseline_tiles(model, run_dir, split, args):
    record = runs.read_record(run_dir)
    samples = get_samples(split, args.split, 1.0)
    ctx = multiprocessing.get_context("spawn")
    if model in spectral.METHODS:
        fn, kw, edges = partial(_spectral_tile, name=model, threshold=record["threshold"]), {}, spectral.EDGES
    else:
        samples = pixels.method_samples(model, samples)
        with open(os.path.join(run_dir, "model.txt")) as f:
            kw = dict(initializer=pixels.init_predictor, initargs=(f.read(),))
        fn, edges = partial(_lightgbm_tile, threshold=record["threshold"]), pixels.EDGES
    with ProcessPoolExecutor(args.workers, mp_context=ctx, **kw) as ex:
        return list(tqdm(ex.map(fn, samples, chunksize=4), total=len(samples), desc=f"{model} {split}")), edges


@torch.no_grad()
def model_tiles(model_name, run_dir, split, args, cache):
    record = runs.read_record(run_dir)
    if cache.get("run_dir") != run_dir:
        ckpt = os.path.join(runs.checkpoint_dir(args.split, args.data_percentage, model_name, record["lr"],
                                                record["epochs"], record["seed"]), "checkpoint_last.pth")
        cache.update(run_dir=run_dir, model=load_weights(build_model(model_name, pretrained=False), ckpt).to(args.device).eval())
    loader = DataLoader(ForestLossDataset(split, args.split, args.data_percentage, P.MIN_CC_SIZE,
                                          **data_kwargs(model_name)),
                        batch_size=P.BATCH_SIZE, num_workers=4)
    out = []
    for batch in tqdm(loader, desc=f"{model_name} seed {record['seed']} {split}"):
        logits = forward(cache["model"], batch["image"].float().to(args.device), batch).float()
        score = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        score[score == 0] = -1e-6  # a tie is "no loss" under argmax (U-TAE's ReLU output ties often at 0, 0)
        for tile, sc, gt in zip(batch["tile"], score, batch["gt_mask"].numpy()):
            out.append((tile, *events.tile_summary(sc, gt, LOGIT_EDGES, 0.0)))
    return out, LOGIT_EDGES


def save(run_dir, split, tiles, edges):
    rows = [(t, *r) for t, ev, _ in tiles for r in ev]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(os.path.join(run_dir, f"events_{split}.csv"), index=False)
    np.savez_compressed(os.path.join(run_dir, f"scores_{split}.npz"), tiles=np.array([t for t, _, _ in tiles]),
                        hist=np.stack([h for _, _, (h, _) in tiles]).astype(np.uint16),
                        totals=np.stack([tot for _, _, (_, tot) in tiles]), edges=edges)


def tuned_events(run_dir, split, labels):
    """events_<split>_tuned.csv of one run: events and predicted components at its tuned cutoff."""
    t = json.load(open(os.path.join(run_dir, "cutoff.json")))["threshold"]
    z = np.load(os.path.join(run_dir, f"score_maps_{split}.npz"))
    rows = []
    for tile, score in zip(z["tiles"], z["scores"]):
        sc = np.nan_to_num(score.astype(np.float64), nan=-np.inf)
        rows += [(tile, *r) for r in events.tile_events(sc >= t, labels[tile], sc)]
    path = os.path.join(run_dir, f"events_{split}_tuned.csv")
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
    return path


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
    p.add_argument("--tuned", action="store_true", help="Table at the validation-tuned cutoffs (CPU; score maps).")
    p.add_argument("--force", action="store_true", help="Recompute existing per-run files.")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", os.cpu_count() or 1)))
    p.add_argument("--run_dirs", nargs="+", default=None, help="Glob(s) of run folders of trained models.")
    p.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    args = p.parse_args()

    cache = {}
    if args.run_dirs:  # any trained runs (e.g. screens), only the per-run score / event files
        for run_dir in sorted({d for g in args.run_dirs for d in glob.glob(g)}):
            if not runs.is_finished(run_dir):
                continue
            model = runs.read_record(run_dir)["model"]
            for split in args.splits:
                if args.force or not os.path.exists(os.path.join(run_dir, f"scores_{split}.npz")):
                    save(run_dir, split, *model_tiles(model, run_dir, split, args, cache))
        return

    out_dir = paths.tables_dir(args.split, args.data_percentage)
    sel = pd.read_csv(os.path.join(out_dir, "selection.csv"))
    table = []  # --models limits what is computed; the table covers every model with files
    labels = {split: {s["sample_id"]: load_label(s["label_path"], P.MIN_CC_SIZE)
                      for s in get_samples(split, args.split, 1.0)} for split in args.splits} if args.tuned else {}
    for row in sel.itertuples():
        for run_dir in row.run_dirs.split():
            run_dir = os.path.join(paths.REPO_ROOT, run_dir)
            for split in args.splits:
                if args.tuned:
                    path = os.path.join(run_dir, f"events_{split}_tuned.csv")
                    ready = all(os.path.exists(os.path.join(run_dir, f)) for f in (f"score_maps_{split}.npz", "cutoff.json"))
                    if not ready:
                        print(f"skipping {run_dir} ({split}): score maps or cutoff.json missing")
                    elif row.model in (args.models or ORDER) and (args.force or not os.path.exists(path)):
                        tuned_events(run_dir, split, labels[split])
                    if os.path.exists(path):
                        for r in summarize(pd.read_csv(path)):
                            table.append({"model": row.display_name, "split": split, "run_dir": run_dir, **r})
                    continue
                path = os.path.join(run_dir, f"events_{split}.csv")
                done = os.path.exists(os.path.join(run_dir, f"scores_{split}.npz"))
                if not args.summary_only and (args.force or not done) and row.model in (args.models or ORDER):
                    save(run_dir, split, *(model_tiles(row.model, run_dir, split, args, cache) if row.model in MODELS
                                           else baseline_tiles(row.model, run_dir, split, args)))
                if os.path.exists(path):
                    for r in summarize(pd.read_csv(path)):
                        table.append({"model": row.display_name, "split": split, "run_dir": run_dir, **r})

    t = pd.DataFrame(table)
    t = t.groupby(["split", "model", "size"], sort=False).mean(numeric_only=True).reset_index()
    name = "events_by_size.csv" if args.tuned else "events_by_size_default.csv"
    t.to_csv(os.path.join(out_dir, name), index=False)
    pd.set_option("display.width", 200)
    for split in args.splits:
        s = t[t.split == split]
        if s.empty:
            continue
        print(f"\n== {split}: event recall (>= 50% of the event's pixels predicted), by event size")
        print(s.pivot(index="model", columns="size", values="event_recall50")[list(events.BIN_NAMES)]
              .reindex(s.model.unique()).round(3).to_string())
        print(f"\n== {split}: precision of predicted components, by predicted size")
        print(s.pivot(index="model", columns="size", values="precision")
              [[f"<{events.SIZE_BINS[0]} (pred only)", *events.BIN_NAMES]].reindex(s.model.unique()).round(3).to_string())
    print(f"\nwrote {os.path.relpath(os.path.join(out_dir, name), paths.REPO_ROOT)} "
          f"({'validation-tuned' if args.tuned else 'default'} cutoffs)")


if __name__ == "__main__":
    main()
