"""Data and output locations, read from paths.txt at the repo root (environment variables override)."""
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load():
    paths = {}
    with open(os.path.join(REPO_ROOT, "paths.txt")) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = (part.strip() for part in line.split("=", 1))
                paths[key] = value
    for key in paths:
        paths[key] = os.environ.get(key, paths[key])
    return {k: v if os.path.isabs(v) else os.path.join(REPO_ROOT, v) for k, v in paths.items()}


_PATHS = _load()
NRT_DATA = _PATHS["NRT_DATA"]
PRITHVI_WEIGHTS = _PATHS["PRITHVI_WEIGHTS"]
CACHE_DIR = _PATHS["CACHE_DIR"]
CHECKPOINT_DIR = _PATHS["CHECKPOINT_DIR"]
SNAPSHOT_DIR = _PATHS["SNAPSHOT_DIR"]
ARTIFACTS_DIR = _PATHS["ARTIFACTS_DIR"]
SPLIT_DIR = os.path.join(REPO_ROOT, "split")
CONFIG_DIR = os.path.join(REPO_ROOT, "configs")


def tables_dir(split_scheme, data_percentage):
    return os.path.join(ARTIFACTS_DIR, "tables", split_scheme, f"datapct-{data_percentage:g}")
