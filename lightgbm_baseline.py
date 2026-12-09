"""Per-pixel LightGBM baseline (forestloss/pixels.py: 63 spectral / index / temporal-difference features,
no spatial context). CPU only.

Protocol, mirroring the trained models: a small hyperparameter grid is screened with seed 0, the best
setting (pooled validation Dice, threshold tuned on validation) is re-run with seeds 1 and 2, and each
seed's model, with its own validation threshold, is applied once to test. A seed changes the sampled
training pixels and LightGBM's bagging. Training uses up to N_PER_CLASS no-loss and loss pixels per
training tile (components < MIN_CC_SIZE px ignored); early stopping on a pixel sample of validation.
Writes artifacts/baselines/<split>/lightgbm/{grid.csv, seed-<s>/} and the selection.csv row.

  python lightgbm_baseline.py [--workers 8] [--method lightgbm_ba]   (lightgbm_ba: before/after dates only)
  python -m sweep.cluster --cpu --cpus 16 --time 12:00:00 lightgbm_baseline.py     (as a cluster CPU job)
"""
import argparse
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import lightgbm as lgb
import numpy as np
import pandas as pd
from tqdm import tqdm

from forestloss import protocol as P
from forestloss import baselines, paths, pixels, selection
from forestloss.data import get_samples

N_PER_CLASS = 300
N_PER_CLASS_EARLY_STOP = 100
MAX_ROUNDS, EARLY_STOP = 2000, 100
COMMON = dict(objective="binary", learning_rate=0.05, min_child_samples=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, verbose=-1)
GRID = [dict(num_leaves=31), dict(num_leaves=127), dict(num_leaves=511)]


def pool(workers, **kw):
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), **kw)


def pixel_sample(samples, n, seed, workers, desc):
    with pool(workers) as ex:
        out = list(tqdm(ex.map(partial(pixels.sample_pixels, n_per_class=n, seed=seed, min_cc_size=P.MIN_CC_SIZE),
                               samples, chunksize=8), total=len(samples), desc=desc))
    return np.concatenate([x for x, _ in out]), np.concatenate([y for _, y in out])


def histograms(booster, samples, workers, desc):
    with pool(workers, initializer=pixels.init_predictor, initargs=(booster.model_to_string(),)) as ex:
        out = list(tqdm(ex.map(partial(pixels.tile_histogram, min_cc_size=P.MIN_CC_SIZE), samples, chunksize=4),
                        total=len(samples), desc=desc))
    return {s["sample_id"]: o for s, o in zip(samples, out)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--method", default="lightgbm", choices=list(pixels.METHODS))
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", os.cpu_count() or 1)))
    p.add_argument("--num_leaves", type=int, default=None,
                   help="Skip the grid and use this tree size (e.g. the 100%%-data choice for a low-data curve).")
    args = p.parse_args()
    grid_settings = [dict(num_leaves=args.num_leaves)] if args.num_leaves else GRID

    NAME = args.method
    feature_names = pixels.feature_names(pixels.METHOD_DATES[NAME])
    samples = {s: pixels.method_samples(NAME, get_samples(s, args.split, args.data_percentage))
               for s in ("training", "validation", "testing")}
    early_stop = pixel_sample(samples["validation"], N_PER_CLASS_EARLY_STOP, 0, args.workers, "validation pixels")

    def fit(params, seed):
        X, y = pixel_sample(samples["training"], N_PER_CLASS, seed, args.workers, f"training pixels (seed {seed})")
        booster = lgb.train(dict(COMMON, **params, seed=seed, num_threads=args.workers),
                            lgb.Dataset(X, y, feature_name=feature_names),
                            num_boost_round=MAX_ROUNDS,
                            valid_sets=[lgb.Dataset(*early_stop, feature_name=feature_names)],
                            callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        val = histograms(booster, samples["validation"], args.workers, "validation")
        k, dice = baselines.best_threshold(val)
        print(f"{params} seed {seed}: {booster.best_iteration} trees, {len(y):,} training pixels, "
              f"validation Dice {dice[k]:.4f} at p >= {pixels.EDGES[k]:.3f}", flush=True)
        return booster, val, k, len(y)

    # Stage 1: the grid, seed 0
    grid, fits = [], {}
    for i, params in enumerate(grid_settings):
        booster, val, k, n = fits[i] = fit(params, 0)
        grid.append({**params, "seed0": baselines.best_threshold(val)[1][k], "trees": booster.best_iteration})
    best = int(np.argmax([g["seed0"] for g in grid]))
    base_dir = baselines.run_dir(args.split, NAME, data_percentage=args.data_percentage)
    os.makedirs(base_dir, exist_ok=True)
    pd.DataFrame(grid).to_csv(os.path.join(base_dir, "grid.csv"), index=False)
    print(f"selected {grid_settings[best]}")

    # Stage 2: seeds 1 and 2 of the selected setting; every seed then once on test
    dirs, values = [], []
    for seed in tuple(P.STAGE1_SEEDS) + tuple(P.STAGE2_SEEDS):
        booster, val, k, n = fits[best] if seed == P.STAGE1_SEEDS[0] else fit(grid_settings[best], seed)
        test = histograms(booster, samples["testing"], args.workers, "testing")
        out_dir = baselines.run_dir(args.split, NAME, seed, args.data_percentage)
        os.makedirs(out_dir, exist_ok=True)
        booster.save_model(os.path.join(out_dir, "model.txt"))
        gain = booster.feature_importance("gain")
        top = {feature_names[i]: float(gain[i] / gain.sum()) for i in np.argsort(-gain)[:10]}
        record = {"model": NAME, "display_name": pixels.METHODS[NAME], "split_scheme": args.split,
                  "data_percentage": args.data_percentage, "seed": seed, "params": dict(COMMON, **grid_settings[best]),
                  "trees": booster.best_iteration, "training_pixels": n, "top_features_gain_share": top}
        values.append(baselines.write_run(out_dir, {"validation": val, "testing": test}, k, pixels.EDGES, record))
        dirs.append(out_dir)

    print(f"validation Dice {np.mean(values):.4f} ± {np.std(values, ddof=1):.4f} over seeds")
    out = paths.tables_dir(args.split, args.data_percentage)
    os.makedirs(out, exist_ok=True)
    selection.update_table(os.path.join(out, "selection.csv"),
                           [baselines.selection_row(NAME, pixels.METHODS[NAME], dirs, values)])


if __name__ == "__main__":
    main()
