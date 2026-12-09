"""Train one model with the shared protocol (forestloss/protocol.py) and record the final-epoch
validation metrics. Test is never evaluated here (evaluate.py does that once, after selection).

  python train.py --model utae --lr 1e-3 --epochs 10 --seed 0

WSD branching (used by sweep/launch.py): the main run saves stable-phase snapshots for shorter budgets,
  python train.py --model utae --lr 1e-3 --epochs 100 --seed 0 --snapshot_budgets 10,25,50
and each shorter budget starts from its snapshot and runs only its decay:
  python train.py --model utae --lr 1e-3 --epochs 10 --seed 0 --init_from <snapshot dir>/stable_ep008.pth
"""
import os

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "NUMEXPR_NUM_THREADS", "GDAL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["GDAL_CACHEMAX"] = "512"

import argparse
import random
import re
from datetime import datetime, timezone

import numpy as np
import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm import tqdm

from forestloss import protocol as P
from forestloss import runs
from forestloss.checkpoint import load_state, release_branches, save_state, save_weights, snapshot_path
from forestloss.data import ForestLossDataset
from forestloss.metrics import evaluate, segmentation_loss
from forestloss.models import MODELS, build_model, data_kwargs, forward
from forestloss.optim import clip_gradients, make_optimizer, set_lr

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id):
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = "1"
    torch.set_num_threads(1)


def _loader(dataset, shuffle, num_workers):
    kwargs = dict(batch_size=P.BATCH_SIZE, shuffle=shuffle, num_workers=num_workers)
    if num_workers > 0:
        kwargs.update(multiprocessing_context="spawn", persistent_workers=True, worker_init_fn=_worker_init)
    return DataLoader(dataset, **kwargs)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--lr", type=float, required=True, help="Peak learning rate (Prithvi: head; backbone x 1/30).")
    p.add_argument("--epochs", type=int, required=True, help="Epoch budget.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--split", default=P.SPLIT_SCHEME, help="split/nrt_<split>.json")
    p.add_argument("--snapshot_budgets", default="", help="Main run: shorter budgets to save WSD snapshots for.")
    p.add_argument("--init_from", default=None, help="Branch run: WSD snapshot to start from (deleted when done).")
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--eval_num_workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--wandb_project", default=None, help="Also log to this Weights & Biases project.")
    p.add_argument("--limit_batches", type=int, default=0, help="Smoke tests: stop each epoch after N batches.")
    p.add_argument("--val_every", type=int, default=1,
                   help="Validate every N epochs (always after the last one), e.g. for long low-data runs.")
    return p.parse_args()


def main():
    args = parse_args()
    spec = MODELS[args.model]
    amp = P.use_amp(spec) and args.device.startswith("cuda")  # fp16 mixed precision needs a GPU
    key = (args.split, args.data_percentage, args.model, args.lr, args.epochs, args.seed)
    record_dir, ckpt_dir = runs.run_dir(*key), runs.checkpoint_dir(*key)
    if runs.is_finished(record_dir):
        print(f"{record_dir} is already finished")
        return
    snapshot_budgets = [int(b) for b in args.snapshot_budgets.replace(",", " ").split()]
    snapshot_epochs = {P.wsd_decay_start(b) for b in snapshot_budgets}
    snapshot_dir = runs.snapshot_dir(args.split, args.data_percentage, args.model, args.lr, args.seed)
    if args.init_from:
        m = re.search(r"stable_ep(\d+)\.pth$", args.init_from)
        if m is None or int(m.group(1)) != P.wsd_decay_start(args.epochs):
            raise ValueError(f"--init_from {args.init_from} is not the decay start of a {args.epochs}-epoch budget "
                             f"(expected stable_ep{P.wsd_decay_start(args.epochs):03d}.pth)")

    seed_everything(args.seed)
    record = {
        "model": args.model, "display_name": spec["display"], "split_scheme": args.split,
        "data_percentage": args.data_percentage, "lr": args.lr, "epochs": args.epochs, "seed": args.seed,
        "pretrained": spec["pretrained"], "norm": spec.get("norm", "dataset"),
        "focal_gamma": spec.get("focal_gamma", 0.0), "dates": spec.get("dates"), "crop": spec.get("crop"), "amp": amp, "init_from": args.init_from,
        "protocol": {k: getattr(P, k) for k in dir(P) if k.isupper()},
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "job_id": os.environ.get("JOB_ID") or os.environ.get("SLURM_JOB_ID"), "status": "running",
    }
    runs.write_json(os.path.join(record_dir, "run.json"), record)

    data_kw = dict(split_scheme=args.split, data_percentage=args.data_percentage, min_cc_size=P.MIN_CC_SIZE,
                   **data_kwargs(args.model))
    train_loader = _loader(ForestLossDataset("training", d4_aug=P.D4_AUG, crop=spec.get("crop"), **data_kw), True,
                           args.num_workers)
    val_loader = _loader(ForestLossDataset("validation", **data_kw), False, args.eval_num_workers)

    device = args.device
    model = build_model(args.model, pretrained=True).to(device)
    print(f"{spec['display']}: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{'fp16 mixed precision' if amp else 'fp32'}")
    optimizer = make_optimizer(model, args.lr, pretrained_backbone=spec["pretrained"])
    scaler = GradScaler(enabled=amp)

    resume = os.path.join(ckpt_dir, "resume_state.pth")
    start_epoch = 0
    if os.path.exists(resume):
        start_epoch = load_state(resume, model, optimizer, scaler)
    elif args.init_from:
        start_epoch = load_state(args.init_from, model, optimizer, scaler)

    if args.wandb_project:
        import wandb
        wandb.init(project=args.wandb_project, name=f"{args.model}/{runs.run_name(args.lr, args.epochs, args.seed)}",
                   id=f"{args.split}_{args.data_percentage:g}_{args.model}_{runs.run_name(args.lr, args.epochs, args.seed)}",
                   resume="allow", config=record)

    metrics_csv = os.path.join(record_dir, "metrics.csv")
    for epoch in range(start_epoch, args.epochs):
        model.train()
        loss_sum, n_seen = 0.0, 0
        for step, batch in tqdm(enumerate(train_loader), total=len(train_loader)):
            if args.limit_batches and step >= args.limit_batches:
                break
            inputs = batch["image"].float().to(device)
            gt = batch["gt_mask"].to(device)
            set_lr(optimizer, epoch, step, len(train_loader), args.epochs)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type="cuda", enabled=amp):
                loss = segmentation_loss(forward(model, inputs, batch), gt, ce_weight=P.CE_WEIGHT, dice_weight=P.DICE_WEIGHT,
                                         focal_gamma=spec.get("focal_gamma", 0.0))
            loss_sum += loss.item() * inputs.size(0)
            n_seen += inputs.size(0)
            scaler.scale(loss).backward()
            clip_gradients(model, optimizer, scaler)
            scaler.step(optimizer)
            scaler.update()
            if step % 10 == 0:
                print(f"Epoch: {epoch}, iteration: {step}, loss: {loss.item()}")

        if (epoch + 1) % args.val_every and epoch < args.epochs - 1:
            print(f"Epoch {epoch + 1}/{args.epochs}: train loss {loss_sum / max(n_seen, 1):.4f}")
            val = None
        else:
            val, _ = evaluate(val_loader, model, device)
        row = {"epoch": epoch + 1, "lr": optimizer.param_groups[-1]["lr"], "train_loss": loss_sum / max(n_seen, 1),
               **{f"val_{k}": v for k, v in (val or {}).items()}}
        if val is not None:
            runs.append_metrics(metrics_csv, row)
            print(f"Epoch {epoch + 1}/{args.epochs}: val Dice_change {val['Dice_change']:.4f}, val loss {val['loss']:.4f}")
            if args.wandb_project:
                wandb.log(row)

        if epoch < args.epochs - 1:
            if os.environ.get("SLURM_JOB_ID"):  # Slurm may preempt and requeue the job
                save_state(resume, model, optimizer, scaler, epoch)
            if epoch + 1 in snapshot_epochs:
                snapshot = snapshot_path(snapshot_dir, epoch + 1)
                save_state(snapshot, model, optimizer, scaler, epoch)
                print(f"Saved WSD stable-phase snapshot after epoch {epoch + 1}: {snapshot}")
                release_branches(snapshot)

    save_weights(model, os.path.join(ckpt_dir, "checkpoint_last.pth"))
    if os.path.exists(resume):
        os.remove(resume)
    if args.init_from and os.path.exists(args.init_from):
        os.remove(args.init_from)  # each snapshot feeds exactly one branch
        print(f"Deleted used WSD snapshot {args.init_from}")
    record.update({f"final_validation_{k}": v for k, v in val.items()})
    record.update(status="finished", finished_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    runs.write_json(os.path.join(record_dir, "run.json"), record)
    if args.wandb_project:
        wandb.finish()


if __name__ == "__main__":
    main()
