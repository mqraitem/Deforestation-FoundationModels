"""Run records. A run is one (split, data percentage, model, lr, epoch budget, seed); its name is
deterministic, so re-launching a configuration finds (and skips or resumes) the same run.

  artifacts/runs/<split>/datapct-<p>/<model>/<run>/run.json          config + final validation metrics
                                                  /metrics.csv       per-epoch train / validation metrics
                                                  /tile_counts_<validation|testing>.csv   (evaluate.py)
  data/checkpoints/<split>/datapct-<p>/<model>/<run>/checkpoint_last.pth (+ resume_state.pth)
  data/wsd_snapshots/<split>/datapct-<p>/<model>/lr-<lr>_seed-<s>/stable_epNNN.pth
"""
import csv
import glob
import json
import os

from forestloss import paths


def run_name(lr, epochs, seed):
    return f"lr-{lr:g}_ep-{epochs}_seed-{seed}"


def _rel(split_scheme, data_percentage, model):
    return os.path.join(split_scheme, f"datapct-{data_percentage:g}", model)


def run_dir(split_scheme, data_percentage, model, lr, epochs, seed):
    return os.path.join(paths.ARTIFACTS_DIR, "runs", _rel(split_scheme, data_percentage, model), run_name(lr, epochs, seed))


def checkpoint_dir(split_scheme, data_percentage, model, lr, epochs, seed):
    return os.path.join(paths.CHECKPOINT_DIR, _rel(split_scheme, data_percentage, model), run_name(lr, epochs, seed))


def snapshot_dir(split_scheme, data_percentage, model, lr, seed):
    return os.path.join(paths.SNAPSHOT_DIR, _rel(split_scheme, data_percentage, model), f"lr-{lr:g}_seed-{seed}")


def log_path(split_scheme, data_percentage, model, lr, epochs, seed):
    return os.path.join(run_dir(split_scheme, data_percentage, model, lr, epochs, seed), "train.log")


def write_json(path, record):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    os.replace(path + ".tmp", path)


def append_metrics(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def is_finished(record_dir):
    path = os.path.join(record_dir, "run.json")
    if not os.path.exists(path):
        return False
    with open(path) as f:
        return json.load(f).get("status") == "finished"


def iter_runs(split_scheme, data_percentage, finished_only=True):
    """run.json records of all runs on this split and data percentage."""
    pattern = os.path.join(paths.ARTIFACTS_DIR, "runs", split_scheme, f"datapct-{data_percentage:g}", "*", "*", "run.json")
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            record = json.load(f)
        if not finished_only or record.get("status") == "finished":
            record["run_dir"] = os.path.dirname(path)
            yield record


def write_tile_counts(path, per_tile):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tile", "tp", "fp", "fn", "tn"])
        for tile in sorted(per_tile):
            w.writerow([tile, *per_tile[tile]])


def read_tile_counts(path):
    with open(path) as f:
        return {r["tile"]: (int(r["tp"]), int(r["fp"]), int(r["fn"])) for r in csv.DictReader(f)}


def read_record(record_dir):
    """run.json of one run."""
    with open(os.path.join(record_dir, "run.json")) as f:
        return json.load(f)
