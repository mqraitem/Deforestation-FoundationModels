"""Final weights, resume states and WSD stable-phase snapshots.

- Final checkpoint: model weights only (the AdamW moments would triple Prithvi-300M's file size).
- Resume state (inside a Slurm job only): full state after every epoch but the last, so a preempted
  and requeued job continues where it stopped. Deleted when the run finishes.
- WSD snapshot: the full state at the end of a shorter budget's stable phase, written by the main
  (100-epoch) run. A branch run starts from it and runs only its decay. Under SGE the main run then
  releases the branch jobs waiting for that snapshot (sweep/release_branches.py).
"""
import os
import random
import subprocess
import sys

import numpy as np
import torch

from forestloss.paths import REPO_ROOT


def save_weights(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model_state_dict": model.state_dict()}, path)
    print(f"Saved weights to {path}")


def load_weights(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"])
    return model


def save_state(path, model, optimizer, scaler, epoch):
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "rng": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(),
            "python": random.getstate(),
        },
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)  # never leave a half-written state behind


def load_state(path, model, optimizer, scaler):
    """Restore a saved state; returns the epoch to continue from."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    scaler.load_state_dict(state["scaler_state_dict"])
    rng = state["rng"]
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng["cuda"])
    np.random.set_state(rng["numpy"])
    random.setstate(rng["python"])
    print(f"Resumed from {path} (completed epoch {state['epoch'] + 1})")
    return state["epoch"] + 1


def snapshot_path(snapshot_dir, stable_epochs):
    return os.path.join(snapshot_dir, f"stable_ep{stable_epochs:03d}.pth")


def release_branches(snapshot):
    """Under SGE, start the branch jobs waiting for `snapshot` now rather than when the main run ends.
    Best effort, in the background: if it fails, the branches still start when the main job finishes."""
    if not os.environ.get("JOB_ID") or os.environ.get("SLURM_JOB_ID"):
        return
    script = os.path.join(REPO_ROOT, "sweep", "release_branches.py")
    try:
        subprocess.Popen([sys.executable, script, "--snapshot", snapshot], start_new_session=True)
    except OSError as exc:
        print(f"Could not launch {script}: {exc!r}")
