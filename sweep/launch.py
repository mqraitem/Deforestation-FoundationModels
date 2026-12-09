"""Submit the training sweep to the cluster (summary section 3, "Training & Selection Protocol").

Stage 1: every model x learning rate, seed 0, all epoch budgets.
Stage 2: seeds 1 and 2 for each model's 3 finalists (needs stage 1 finished; see select_runs.py).

Per (model, lr, seed) there is one 100-epoch main run, which saves a stable-phase snapshot at the decay
start of each shorter budget that is needed (epoch 8 / 20 / 40 for 10 / 25 / 50). Each shorter budget is a
branch job that waits for the main job (-hold_jid), starts from its snapshot and runs only its decay.
Under SGE the main run releases a branch as soon as its snapshot exists (sweep/release_branches.py).

  python sweep/launch.py --stage 1 [--models utae unet3d] [--lrs 1e-3] [--dry_run]
  python sweep/launch.py --stage 1 --models prithvi_300m_focal --lrs 1e-3 3e-4 --budgets 10 25   (a screen)
  python sweep/launch.py --stage 1 --models prithvi_300m_focal --lrs 3e-4 --budgets 10 25 --seeds 1 2
The main run of a (model, lr, seed) is its longest budget (100 in the full sweep).
  python sweep/launch.py --stage 2 [--models utae]
Safe to re-run: finished runs and jobs already queued (same name) are skipped.
"""
import argparse
import glob
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forestloss import protocol as P  # noqa: E402
from forestloss import runs, selection  # noqa: E402
from forestloss.checkpoint import snapshot_path  # noqa: E402
from forestloss.models import MODELS  # noqa: E402
from forestloss.paths import REPO_ROOT  # noqa: E402
from sweep import cluster  # noqa: E402

# Cluster resources per model (main run): GPU memory and wall time. Measured on BU SCC at batch 16:
# Prithvi-300M 40 GiB, Prithvi-100M 24, U-TAE 10 (fp16), TSViT 1.4; fp32 CNNs need more.
# Prithvi asks for compute capability >= 8.9 (L40S / L40 / RTX 6000 Ada): ~3x faster than RTX 8000.
RESOURCES = {
    "prithvi_300m": ("48G", "48:00:00", "8.9"),
    "prithvi_300m_scratch": ("48G", "48:00:00", "8.9"),
    "prithvi_300m_prinorm": ("48G", "48:00:00", "8.9"),
    "prithvi_100m_prinorm": ("32G", "36:00:00", "8.9"),
    "prithvi_300m_focal": ("48G", "48:00:00", "8.9"),
    "prithvi_300m_2x": ("48G", "48:00:00", "8.9"),
    "prithvi_300m_msdiff": ("48G", "48:00:00", "8.9"),
    "prithvi_300m_prinorm_noraw": ("48G", "48:00:00", "8.9"),
    "prithvi_300m_scratch_noraw": ("48G", "48:00:00", "8.9"),
    "prithvi_100m": ("32G", "36:00:00", "8.9"),
    "prithvi_100m_scratch": ("32G", "36:00:00", "8.9"),
    "utae": ("32G", "36:00:00", None),
    "unet3d": ("48G", "36:00:00", None),
    "unet2d": ("48G", "36:00:00", None),
    "tsvit": (None, "24:00:00", None),
}
# Date ablation (*_ba: before/after only): half the frames, same requests as the 4-date model.
RESOURCES.update({f"{m}_ba": RESOURCES[m] for m in ("prithvi_300m_prinorm", "prithvi_300m_scratch", "utae", "unet3d",
                                                     "unet2d", "tsvit")})
BRANCH_TIME = "24:00:00"
EXTRA_TRAIN_ARGS = []  # passed to every train.py call (e.g. --val_every)


def plan(stage, models, lrs, split, data_percentage, budgets=P.EPOCH_BUDGETS, seeds=P.STAGE1_SEEDS):
    """{(model, lr, seed): set of epoch budgets to run}."""
    jobs = {}
    if stage == 1:
        for model in models:
            for lr in lrs:
                for seed in seeds:
                    jobs[(model, lr, seed)] = set(budgets)
        return jobs
    table = selection.collect(split, data_percentage)
    for model in models:
        configs = table.get(model, {})
        if not selection.stage1_complete(configs):
            print(f"{model}: stage 1 incomplete, skipped")
            continue
        for lr, epochs in selection.finalists(configs):
            if lr in lrs:
                for seed in P.STAGE2_SEEDS:
                    jobs.setdefault((model, lr, seed), set()).add(epochs)
    return jobs


def submit_tree(model, lr, seed, budgets, split, dp, active, dry_run):
    """The main run plus the branch runs of `budgets` for one (model, lr, seed)."""
    gpu_mem, main_time, gpu_c = RESOURCES[model]
    snap_dir = runs.snapshot_dir(split, dp, model, lr, seed)
    main = max(budgets)
    branches = sorted(b for b in budgets if b != main)

    def status(epochs):
        tag = "" if dp == 1.0 else f"_dp{dp:g}"  # distinct names per data fraction (queued-job dedup)
        name = cluster.job_name(f"{model}{tag}_{runs.run_name(lr, epochs, seed)}")
        if runs.is_finished(runs.run_dir(split, dp, model, lr, epochs, seed)):
            return name, "done", None
        return name, ("queued" if name in active else "todo"), active.get(name)

    def submit(epochs, extra, time, hold):
        name, state, job_id = status(epochs)
        if state != "todo":
            return state, job_id
        cmd = ["train.py", "--model", model, "--lr", f"{lr:g}", "--epochs", str(epochs), "--seed", str(seed),
               "--split", split, "--data_percentage", f"{dp:g}", *EXTRA_TRAIN_ARGS, *extra]
        if dry_run:
            print(f"[dry-run] {name} hold={hold}: python {' '.join(cmd)}")
            return "submitted", f"<{name}>"
        log = runs.log_path(split, dp, model, lr, epochs, seed)
        return "submitted", cluster.submit(cmd, log, name, time=time, gpu_mem=gpu_mem, gpu_c=gpu_c, hold=hold)

    todo = [b for b in branches if status(b)[1] == "todo"]
    main_state = status(main)[1]
    branch_queued = any(status(b)[1] == "queued" for b in branches)
    if main_state == "todo" and not dry_run and not branch_queued:  # a queued branch may still need them
        for stale in glob.glob(os.path.join(snap_dir, "stable_ep*.pth")):  # from an earlier, dead main run
            print(f"removing stale snapshot {stale}")
            os.remove(stale)
    main_state, main_id = submit(main, ["--snapshot_budgets", ",".join(map(str, todo))] if todo else [],
                                 main_time, None)
    states = {main: main_state}
    for b in branches:
        snapshot = snapshot_path(snap_dir, P.wsd_decay_start(b))
        if main_state == "done" and b in todo and not os.path.exists(snapshot):
            states[b] = "MISSING SNAPSHOT (main run finished without it; rerun the main run)"
            continue
        hold = main_id if main_state in ("submitted", "queued") else None
        states[b], _ = submit(b, ["--init_from", snapshot], BRANCH_TIME, hold)
    print(f"{model:18s} lr={lr:<7g} seed={seed}: " + ", ".join(f"ep{b}={s}" for b, s in sorted(states.items())))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", type=int, choices=[1, 2], required=True)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--lrs", nargs="+", type=float, default=list(P.LEARNING_RATES))
    p.add_argument("--budgets", nargs="+", type=int, default=list(P.EPOCH_BUDGETS), help="Stage 1 epoch budgets.")
    p.add_argument("--seeds", nargs="+", type=int, default=list(P.STAGE1_SEEDS),
                   help="Stage 1 seeds (e.g. extra seeds for a screen's best settings).")
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--val_every", type=int, default=1, help="train.py --val_every (long low-data runs).")
    args = p.parse_args()
    if args.val_every > 1:
        EXTRA_TRAIN_ARGS.extend(["--val_every", str(args.val_every)])

    os.chdir(REPO_ROOT)
    active = {} if args.dry_run else cluster.active_jobs()
    for (model, lr, seed), budgets in plan(args.stage, args.models, args.lrs, args.split, args.data_percentage, args.budgets,
                                     args.seeds).items():
        submit_tree(model, lr, seed, budgets, args.split, args.data_percentage, active, args.dry_run)
    if not args.dry_run and cluster.scheduler() == "sge":  # branches whose snapshot already exists
        subprocess.run([sys.executable, "sweep/release_branches.py"], check=False)


if __name__ == "__main__":
    main()
