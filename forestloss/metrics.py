"""Loss and metrics (summary section 3).

Loss: CE + DICE_WEIGHT x soft Dice of the loss class; pixels labelled -1 are ignored by both.
Metric: micro Dice of the loss class, 2 TP / (2 TP + FP + FN) with TP / FP / FN summed over all
pixels of all tiles (ignored pixels excluded). evaluate() also returns the per-tile counts, which
report.py resamples by spatial cluster.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from forestloss.data import IGNORE_INDEX
from forestloss.models import forward

LOSS_CLASS = 1


def dice_loss(pred, mask, eps=1.0, class_indices=(LOSS_CLASS,)):
    """Soft Dice, batch-aggregated: TP / FP / FN pooled over the whole batch before the ratio, so
    tiles without loss pixels do not give near-zero gradients. pred: (B, C, H, W) logits."""
    n_classes = pred.size(1)
    probs = torch.softmax(pred, dim=1)
    valid = (mask != IGNORE_INDEX).float()
    onehot = F.one_hot(mask.clamp(min=0), num_classes=n_classes).permute(0, 3, 1, 2).float()
    onehot = onehot * valid.unsqueeze(1)
    losses = []
    for c in class_indices:
        p_c = probs[:, c] * valid
        g_c = onehot[:, c]
        tp = (p_c * g_c).sum()
        fp = (p_c * (1 - g_c)).sum()
        fn = ((1 - p_c) * g_c).sum()
        losses.append(1.0 - (2 * tp + eps) / (2 * tp + fp + fn + eps))
    return sum(losses) / len(losses)


def segmentation_loss(pred, mask, ce_weight=1.0, dice_weight=0.0, focal_gamma=0.0):
    """CE (focal CE if focal_gamma > 0: each pixel's CE x (1 - p_true)^gamma) + dice_weight x Dice."""
    mask = mask.long()
    if focal_gamma > 0:
        ce = nn.functional.cross_entropy(pred, mask, ignore_index=IGNORE_INDEX, reduction="none")
        valid = mask != IGNORE_INDEX
        ce = (ce * (1 - torch.exp(-ce)) ** focal_gamma)[valid]
        total = ce_weight * (ce.mean() if ce.numel() else pred.sum() * 0)
    else:
        total = ce_weight * nn.functional.cross_entropy(pred, mask, ignore_index=IGNORE_INDEX)
    if dice_weight > 0:
        total = total + dice_weight * dice_loss(pred, mask)
    return total


def tile_counts(pred_logits, gt):
    """Per-tile (tp, fp, fn, tn) of the loss class: (B, 4) int64. Ignored pixels count nowhere."""
    pred = pred_logits.argmax(dim=1)
    valid = gt != IGNORE_INDEX
    p1, g1 = (pred == LOSS_CLASS) & valid, (gt == LOSS_CLASS) & valid
    p0, g0 = (pred != LOSS_CLASS) & valid, (gt != LOSS_CLASS) & valid
    return torch.stack([(p1 & g1).sum((1, 2)), (p1 & g0).sum((1, 2)),
                        (p0 & g1).sum((1, 2)), (p0 & g0).sum((1, 2))], dim=1)


def dice(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom > 0 else float("nan")


def summarize(counts):
    """Metrics from summed (tp, fp, fn, tn) of the loss class."""
    tp, fp, fn, tn = (int(v) for v in counts)
    total = tp + fp + fn + tn
    d_change, d_background = dice(tp, fp, fn), dice(tn, fn, fp)
    return {
        "Dice_change": d_change,
        "Dice_background": d_background,
        "mDice": float(np.nanmean([d_change, d_background])),
        "Precision_change": tp / (tp + fp) if tp + fp else float("nan"),
        "Recall_change": tp / (tp + fn) if tp + fn else float("nan"),
        "Predicted_fraction_change": (tp + fp) / total if total else float("nan"),
        "Ground_truth_fraction_change": (tp + fn) / total if total else float("nan"),
    }


@torch.no_grad()
def evaluate(loader, model, device):
    """Returns (metrics dict incl. mean CE "loss", {tile: (tp, fp, fn, tn)})."""
    model.eval()
    per_tile, loss_sum = {}, 0.0
    for batch in tqdm(loader, total=len(loader)):
        inputs = batch["image"].to(device).float()
        gt = batch["gt_mask"].to(device)
        pred = forward(model, inputs, batch)
        loss_sum += segmentation_loss(pred, gt).item() * inputs.size(0)
        for tile, c in zip(batch["tile"], tile_counts(pred, gt).cpu().numpy()):
            assert tile not in per_tile
            per_tile[tile] = tuple(int(v) for v in c)
    metrics = summarize(np.sum(list(per_tile.values()), axis=0))
    metrics["loss"] = loss_sum / len(loader.dataset)
    return metrics, per_tile
