"""Save per-pixel loss scores of the selected runs, for the error analyses (analysis.py) and figures.

Per run and split: <run dir>/score_maps_<split>.npz with tiles (N,) and scores (N, 224, 224) float16:
trained models: logit of loss minus logit of no loss (ties -> -1e-6, as argmax); LightGBM: loss
probability; spectral baselines: index drop (NaN where unscored). The run's thresholds are in run.json
(default) and cutoff.json (validation-tuned, from pr_curves.py). About 100 KB per tile.

  python -m sweep.cluster --time 6:00:00 --gpu_mem 24G save_maps.py [--models prithvi_300m_prinorm utae]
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

from forestloss import paths, pixels, runs, spectral
from forestloss import protocol as P
from forestloss.checkpoint import load_weights
from forestloss.data import ForestLossDataset, get_samples
from forestloss.models import MODELS, build_model, data_kwargs, forward
from forestloss.selection import ORDER

SPLITS = ("validation", "testing")


def _spectral_map(sample, name):
    return spectral.drops(sample["hls_paths"])[name].astype(np.float16)


def _lightgbm_map(sample):
    return pixels._BOOSTER.predict(pixels.features(sample["hls_paths"]), num_threads=1).reshape(224, 224).astype(np.float16)


@torch.no_grad()
def model_maps(model_name, run_dir, split, args):
    rec = runs.read_record(run_dir)
    ckpt = os.path.join(runs.checkpoint_dir(args.split, args.data_percentage, model_name, rec["lr"], rec["epochs"],
                                            rec["seed"]), "checkpoint_last.pth")
    model = load_weights(build_model(model_name, pretrained=False), ckpt).to(args.device).eval()
    data = ForestLossDataset(split, args.split, args.data_percentage, P.MIN_CC_SIZE,
                             **data_kwargs(model_name))
    tiles, maps = [], []
    for batch in tqdm(DataLoader(data, batch_size=P.BATCH_SIZE, num_workers=4), desc=f"{model_name} s{rec['seed']} {split}"):
        logits = forward(model, batch["image"].float().to(args.device), batch).float()
        score = (logits[:, 1] - logits[:, 0]).cpu().numpy()
        score[score == 0] = -1e-6
        tiles += list(batch["tile"])
        maps.append(score.astype(np.float16))
    return tiles, np.concatenate(maps)


def baseline_maps(model, run_dir, split, args):
    samples = get_samples(split, args.split, 1.0)
    kw = {}
    if model in spectral.METHODS:
        fn = partial(_spectral_map, name=model)
    else:
        samples = pixels.method_samples(model, samples)
        with open(os.path.join(run_dir, "model.txt")) as f:
            kw = dict(initializer=pixels.init_predictor, initargs=(f.read(),))
        fn = _lightgbm_map
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn"), **kw) as ex:
        maps = list(tqdm(ex.map(fn, samples, chunksize=4), total=len(samples), desc=f"{model} {split}"))
    return [s["sample_id"] for s in samples], np.stack(maps)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--models", nargs="+", default=None, choices=ORDER)
    p.add_argument("--force", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", os.cpu_count() or 1)))
    args = p.parse_args()

    sel = pd.read_csv(os.path.join(paths.tables_dir(args.split, args.data_percentage), "selection.csv"))
    sel = sel[sel.model.isin(args.models or ORDER)]
    for row in sel.itertuples():
        for run_dir in row.run_dirs.split():
            run_dir = os.path.join(paths.REPO_ROOT, run_dir)
            for split in SPLITS:
                out = os.path.join(run_dir, f"score_maps_{split}.npz")
                if os.path.exists(out) and not args.force:
                    continue
                tiles, maps = (model_maps(row.model, run_dir, split, args) if row.model in MODELS
                               else baseline_maps(row.model, run_dir, split, args))
                np.savez_compressed(out, tiles=np.array(tiles), scores=maps)


if __name__ == "__main__":
    main()
