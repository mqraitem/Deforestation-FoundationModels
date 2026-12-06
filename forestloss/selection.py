"""Two-stage model selection on validation (summary section 3), from the runs' final-epoch validation Dice.

Stage 1: every (lr, epoch budget) of a model is trained with seed 0; the N_FINALISTS best by seed-0
validation Dice are the finalists. Stage 2: the finalists are trained with seeds 1 and 2. The finalist
with the best 3-seed mean (ties: lower seed SD) is the model's selected setting, evaluated once on test.
Only finalists are eligible, even if another setting got extra seeds (e.g. a stage-2 main run).
"""
import math
import os
import statistics

import pandas as pd

from forestloss import protocol as P
from forestloss import pixels, runs, spectral
from forestloss.models import MODELS

ALL_SEEDS = tuple(P.STAGE1_SEEDS) + tuple(P.STAGE2_SEEDS)
ORDER = list(MODELS) + list(spectral.METHODS) + list(pixels.METHODS)  # row order of the tables


def collect(split_scheme, data_percentage):
    """{model: {(lr, epochs): {seed: (final validation Dice_change, run record)}}} of finished runs."""
    table = {}
    for rec in runs.iter_runs(split_scheme, data_percentage):
        value = rec.get("final_validation_Dice_change")
        if value is None or not math.isfinite(value):
            print(f"skipping {rec['run_dir']}: final validation Dice {value}")
            continue
        table.setdefault(rec["model"], {}).setdefault((rec["lr"], rec["epochs"]), {})[rec["seed"]] = (value, rec)
    return table


def finalists(configs):
    """The N_FINALISTS (lr, epochs) with the best seed-0 validation Dice."""
    screened = [(seeds[P.STAGE1_SEEDS[0]][0], cfg) for cfg, seeds in configs.items() if P.STAGE1_SEEDS[0] in seeds]
    return [cfg for _, cfg in sorted(screened, key=lambda x: -x[0])[:P.N_FINALISTS]]


def stage1_complete(configs):
    return len([c for c, s in configs.items() if P.STAGE1_SEEDS[0] in s]) == len(P.LEARNING_RATES) * len(P.EPOCH_BUDGETS)


def select(configs, require_full_grid=True):
    """(selected (lr, epochs) or None if stage 1 or 2 is incomplete, rows for every finalist).
    require_full_grid=False: stage 1 is whatever settings were screened (e.g. a Prithvi variant screened
    on a few settings); the finalist rule is unchanged."""
    rows = []
    for cfg in finalists(configs):
        seeds = configs[cfg]
        values = [seeds[s][0] for s in ALL_SEEDS if s in seeds]
        complete = all(s in seeds for s in ALL_SEEDS)
        rows.append({"lr": cfg[0], "epochs": cfg[1], "seeds": [s for s in ALL_SEEDS if s in seeds],
                     "values": values, "complete": complete, "mean": statistics.fmean(values),
                     "sd": statistics.stdev(values) if len(values) > 1 else 0.0,
                     "run_dirs": [seeds[s][1]["run_dir"] for s in ALL_SEEDS if s in seeds]})
    if (require_full_grid and not stage1_complete(configs)) or not rows or not all(r["complete"] for r in rows):
        return None, rows
    best = max(rows, key=lambda r: (r["mean"], -r["sd"]))
    return (best["lr"], best["epochs"]), rows


def update_table(path, rows):
    """Write rows (dicts with a "model" key) to the CSV at path, keeping the rows of other models."""
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path, float_precision="round_trip")  # exact floats
        new = pd.concat([old[~old.model.isin(new.model)], new])
    new.sort_values("model", key=lambda m: m.map(ORDER.index), kind="stable").to_csv(path, index=False)
    print(f"wrote {path}")
