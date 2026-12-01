"""AdamW, warmup-stable-decay learning rate, gradient clipping (summary section 3)."""
import torch

from forestloss import protocol as P


def make_optimizer(model, lr, pretrained_backbone):
    """AdamW. Pretrained Prithvi: the backbone (parameters under "backbone.") at lr * BACKBONE_LR_RATIO,
    everything else at lr. Other models (including Prithvi from scratch): one group at lr. Each group keeps
    its peak LR in "target_lr"."""
    if not pretrained_backbone:
        groups = [{"params": list(model.parameters()), "target_lr": lr, "name": "all"}]
    else:
        backbone = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
        head = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
        groups = [{"params": backbone, "target_lr": lr * P.BACKBONE_LR_RATIO, "name": "backbone"},
                  {"params": head, "target_lr": lr, "name": "head_fusion"}]
    for g in groups:
        g["lr"] = g["target_lr"]
    optimizer = torch.optim.AdamW(groups, weight_decay=P.WEIGHT_DECAY)
    for g in optimizer.param_groups:
        print(f"  lr group {g['name']}: target_lr={g['target_lr']:g}, params={sum(p.numel() for p in g['params']):,}")
    return optimizer


def wsd_factor(t, n_epochs):
    """LR multiplier at fractional epoch t: linear warmup 0.01 -> 1 over WARMUP_EPOCHS, constant 1, then
    linear decay to LR_MIN_FACTOR over the last WSD_DECAY_FRAC of n_epochs. The warmup and stable phase
    do not depend on n_epochs, so all budgets share their prefix exactly (WSD branching)."""
    if P.WARMUP_EPOCHS > 0 and t < P.WARMUP_EPOCHS:
        return 0.01 + (1.0 - 0.01) * (t / P.WARMUP_EPOCHS)
    start = P.wsd_decay_start(n_epochs)
    if t < start:
        return 1.0
    progress = min(max((t - start) / max(n_epochs - start, 1e-12), 0.0), 1.0)
    return P.LR_MIN_FACTOR + (1.0 - P.LR_MIN_FACTOR) * (1.0 - progress)


def set_lr(optimizer, epoch, step, steps_per_epoch, n_epochs):
    """Set every group's LR for this optimizer step (called before each step)."""
    factor = wsd_factor(epoch + step / max(1, steps_per_epoch), n_epochs)
    for g in optimizer.param_groups:
        g["lr"] = g["target_lr"] * factor


def clip_gradients(model, optimizer, scaler):
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), P.MAX_GRAD_NORM)
