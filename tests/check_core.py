"""Fast CPU checks of the core pieces (no imagery needed): python tests/check_core.py"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from forestloss import protocol as P  # noqa: E402
from forestloss import data, metrics, optim, selection  # noqa: E402
from forestloss.checkpoint import load_state, save_state  # noqa: E402
from forestloss.models import MODELS, NUM_FRAMES, build_model, forward  # noqa: E402


def check_fmask_bits():
    fmask = np.array([0, 1, 2, 4, 8, 16, 32, 64, 128, data.NODATA_VALUE], dtype=np.int16)
    # bits 0-4 (cirrus, cloud, adjacent, shadow, snow) and nodata are contaminated; water / aerosol are not
    assert data.fmask_to_contaminated(fmask).tolist() == [0, 1, 1, 1, 1, 1, 0, 0, 0, 1]


def check_small_components_ignored():
    mask = np.zeros((20, 20), bool)
    mask[0:3, 0] = True          # 3 px  -> ignored
    mask[10:14, 10:13] = True    # 12 px -> kept
    out = data.ignore_small_components(mask, 10)
    assert (out[0:3, 0] == data.IGNORE_INDEX).all() and (out[10:14, 10:13] == 1).all()
    assert (out == 1).sum() == 12 and (out == -1).sum() == 3


def check_micro_dice_and_ignore():
    gt = torch.tensor([[[1, 1, 0, -1], [0, 0, 1, -1]]])                 # (1, 2, 4)
    pred_cls = torch.tensor([[[1, 0, 1, 1], [0, 0, 1, 0]]])
    logits = torch.stack([1 - pred_cls, pred_cls], dim=1).float()      # argmax = pred_cls
    tp, fp, fn, tn = metrics.tile_counts(logits, gt)[0].tolist()
    assert (tp, fp, fn, tn) == (2, 1, 1, 2)                              # ignored pixels count nowhere
    m = metrics.summarize((tp, fp, fn, tn))
    assert abs(m["Dice_change"] - 4 / 6) < 1e-12 and abs(m["Dice_background"] - 4 / 6) < 1e-12


def check_loss_ignores_ignored_pixels():
    torch.manual_seed(0)
    pred = torch.randn(2, 2, 8, 8)
    mask = torch.randint(0, 2, (2, 8, 8))
    mask[:, :2] = -1
    pred2 = pred.clone()
    pred2[:, :, :2] = torch.randn(2, 2, 2, 8) * 10
    a = metrics.segmentation_loss(pred, mask, dice_weight=2.0)
    b = metrics.segmentation_loss(pred2, mask, dice_weight=2.0)
    assert torch.allclose(a, b)


def check_wsd_schedule():
    assert [P.wsd_decay_start(b) for b in P.EPOCH_BUDGETS] == [8, 20, 40, 80]
    for b in P.EPOCH_BUDGETS:
        start = P.wsd_decay_start(b)
        for t in np.arange(0, start, 0.25):  # warmup + stable phase identical for every budget
            assert optim.wsd_factor(t, b) == optim.wsd_factor(t, P.MAIN_BUDGET)
        assert optim.wsd_factor(start, b) == 1.0
        assert abs(optim.wsd_factor(b, b) - P.LR_MIN_FACTOR) < 1e-12
    assert optim.wsd_factor(0, 10) == 0.01


def check_prithvi_lr_groups():
    model = torch.nn.ModuleDict({"backbone": torch.nn.Linear(2, 2), "head": torch.nn.Linear(2, 2)})
    opt = optim.make_optimizer(model, 1e-3, pretrained_backbone=True)
    lrs = {g["name"]: g["target_lr"] for g in opt.param_groups}
    assert lrs == {"backbone": 1e-3 / 30, "head_fusion": 1e-3}
    assert len(optim.make_optimizer(model, 1e-3, pretrained_backbone=False).param_groups) == 1


def check_state_round_trip():
    """A run continued from a saved state (resume / WSD branch) matches one that never stopped."""
    def make():
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.5), torch.nn.Linear(8, 2))
        return model, optim.make_optimizer(model, 1e-2, pretrained_backbone=False), torch.amp.GradScaler(enabled=False)

    def step(model, opt, scaler):
        x = torch.randn(16, 4)  # draws from the global RNG, like shuffling and augmentation
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()

    m1, o1, s1 = make()
    step(m1, o1, s1)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "stable_ep001.pth")
        save_state(path, m1, o1, s1, epoch=0)
        step(m1, o1, s1)
        m2, o2, s2 = make()
        assert load_state(path, m2, o2, s2) == 1
        step(m2, o2, s2)
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))


def check_selection_rule():
    def cfgs(rows):
        return {cfg: {s: (v, {"run_dir": f"{cfg}-{s}"}) for s, v in seeds.items()} for cfg, seeds in rows.items()}

    rows = {(lr, ep): {0: 0.40} for lr in P.LEARNING_RATES for ep in P.EPOCH_BUDGETS}  # full stage 1
    rows.update({(1e-3, 10): {0: 0.60, 1: 0.55, 2: 0.55},
                 (1e-3, 25): {0: 0.59, 1: 0.58, 2: 0.58},
                 (3e-4, 25): {0: 0.58, 1: 0.57, 2: 0.57},
                 (3e-4, 50): {0: 0.50, 1: 0.70, 2: 0.70}})  # best mean but not a finalist: not eligible
    choice, finals = selection.select(cfgs(rows))
    assert [(r["lr"], r["epochs"]) for r in finals] == [(1e-3, 10), (1e-3, 25), (3e-4, 25)]
    assert choice == (1e-3, 25)
    del rows[(1e-4, 100)]
    assert selection.select(cfgs(rows))[0] is None          # stage 1 incomplete -> no selection
    rows[(1e-4, 100)] = {0: 0.40}
    del rows[(3e-4, 25)][2]
    assert selection.select(cfgs(rows))[0] is None          # stage 2 incomplete -> no selection


def check_baseline_thresholds():
    from forestloss import baselines
    edges = np.array([0.0, 0.5, 1.0])
    score = np.array([0.2, 0.7, 0.9, np.nan, 0.6, 0.1])
    label = np.array([0, 1, 1, 1, -1, 1])  # unscored loss pixel -> fn; ignored pixel nowhere
    h, totals = baselines.histogram(score, label, edges)
    assert baselines.counts_at(h, totals, 1) == (2, 0, 2, 1)   # called loss if score >= 0.5
    assert baselines.counts_at(h, totals, 0) == (3, 1, 1, 0)
    k, dice = baselines.best_threshold({"t": (h, totals)})
    assert k == 0 and abs(dice[0] - 6 / 8) < 1e-12 and abs(dice[1] - 4 / 6) < 1e-12


def check_tile_events():
    from forestloss import events
    gt = np.zeros((30, 30), int)
    gt[0:4, 0:4] = 1        # 16 px event
    gt[10:12, 10:12] = -1   # 4 px ignored component
    pred = np.zeros((30, 30), bool)
    pred[0:2, 0:4] = True   # covers 8 px of the event
    pred[10, 10] = True     # touches only the ignored component: left out
    pred[20:22, 20:22] = True  # false positive, 4 px
    rows = sorted(r[:3] for r in events.tile_events(pred, gt))
    assert rows == [("event", 16, 8), ("pred", 4, 0), ("pred", 8, 8)], rows
    score = np.where(pred, 1.0, 0.0)
    score[0, 0] = 2.0
    ev = [r for r in events.tile_events(pred, gt, score) if r[0] == "event"]
    assert ev == [("event", 16, 8, 2.0, 1.0)], ev   # 8 of 16 pixels >= 1: upper median is 1
    assert events.size_bin(np.array([9, 10, 24, 25, 500])).tolist() == [-1, 0, 0, 1, 3]


def check_split_separation():
    import json
    import pandas as pd
    from scipy.spatial import cKDTree
    split = json.load(open(os.path.join(data.paths.SPLIT_DIR, "nrt_spatial_gap3_v2.json")))["split"]
    tiles = pd.read_csv(os.path.join(data.paths.SPLIT_DIR, "tiles.csv"))
    assert set(split) == set(tiles.sample_id)                # no tile dropped
    tiles["split"] = tiles.sample_id.map(split)
    assert tiles.split.value_counts().to_dict() == {"training": 4682, "validation": 586, "testing": 603}
    tr, ev = tiles[tiles.split == "training"], tiles[tiles.split != "training"]
    dist = cKDTree(np.c_[tr.r, tr.c]).query(np.c_[ev.r, ev.c], p=np.inf)[0]
    assert dist.min() > 3                                    # > 3 empty grid cells (~27 km)


def check_sge_command():
    from sweep import cluster
    cmd = cluster.sge_command(["train.py", "--model", "utae"], "/tmp/x.log", "utae_lr-0.001_ep-10_seed-0",
                              time="24:00:00", gpu_mem="32G", gpu_c="8.9", hold="123")
    s = " ".join(cmd)
    for part in ("-l gpus=1", "-l gpu_c=8.9", "-l gpu_memory=32G", "-hold_jid 123", "-l h_rt=24:00:00",
                 "sweep/job.sh train.py --model utae"):
        assert part in s, part
    assert cluster.job_name("3dunet_x") == "j3dunet_x"


def check_models_build_and_run():
    for name in MODELS:
        torch.manual_seed(0)
        model = build_model(name, pretrained=False).eval()
        dates = MODELS[name].get("dates", range(NUM_FRAMES))
        batch = {"doys": torch.tensor([[[100, 120, 130, 150][i] for i in dates]])}
        with torch.no_grad():
            out = forward(model, torch.randn(1, 6, len(dates), 224, 224), batch)
        assert out.shape == (1, 2, 224, 224), (name, out.shape)


if __name__ == "__main__":
    checks = [v for k, v in sorted(globals().items()) if k.startswith("check_")]
    for check in checks:
        check()
        print(f"ok  {check.__name__}")
    print(f"{len(checks)} checks passed")
