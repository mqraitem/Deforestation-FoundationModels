"""Event-level (connected-component) view of a predicted loss mask (docs/next_steps, step 6).

An event is an 8-connected loss component of the label with at least MIN_CC_SIZE pixels (smaller ones
are ignored, as in training and Dice). For each event: its size and how many of its pixels were
predicted. For each predicted component: its size and whether it touches an event; predicted
components that touch only ignored (< MIN_CC_SIZE px) label components are left out.
"""
import numpy as np
from scipy.ndimage import label as cc_label

SIZE_BINS = (10, 25, 100, 500)
BIN_NAMES = ("10-24", "25-99", "100-499", "500+")
_EIGHT = np.ones((3, 3), dtype=np.uint8)


def size_bin(sizes):
    """Index into BIN_NAMES (-1 below SIZE_BINS[0])."""
    return np.digitize(sizes, SIZE_BINS) - 1


def tile_events(pred, gt_mask, score=None):
    """pred (H, W) bool; gt_mask (H, W) with 1 loss, 0 no loss, -1 ignored small component; score
    (H, W) float, optional (-inf where unscored). Returns rows (kind, size, overlap, max_score,
    median_score): kind "event" (overlap = predicted pixels of the event; max / upper-median score of
    its pixels, so the event is touched at threshold t iff max >= t, and >= 50% predicted iff
    median >= t) or "pred" (overlap = event pixels it covers; scores NaN)."""
    rows = []
    gt_lab, n_gt = cc_label(gt_mask != 0, structure=_EIGHT)
    if n_gt:
        sizes = np.bincount(gt_lab.ravel(), minlength=n_gt + 1)
        hit = np.bincount(gt_lab[pred], minlength=n_gt + 1)
        kept = np.unique(gt_lab[gt_mask == 1])
        kept = kept[kept > 0]
        top, med = np.full(n_gt + 1, np.nan), np.full(n_gt + 1, np.nan)
        if score is not None and len(kept):
            idx = np.flatnonzero(gt_mask.ravel() == 1)
            lab, val = gt_lab.ravel()[idx], score.ravel()[idx]
            order = np.lexsort((val, lab))
            lab, val = lab[order], val[order]
            start = np.searchsorted(lab, kept)
            n = sizes[kept]
            top[kept], med[kept] = val[start + n - 1], val[start + n // 2]
        rows += [("event", int(sizes[i]), int(hit[i]), top[i], med[i]) for i in kept]
    pr_lab, n_pr = cc_label(pred, structure=_EIGHT)
    if n_pr:
        sizes = np.bincount(pr_lab.ravel(), minlength=n_pr + 1)
        on_event = np.bincount(pr_lab[gt_mask == 1], minlength=n_pr + 1)
        on_ignored = np.bincount(pr_lab[gt_mask == -1], minlength=n_pr + 1)
        rows += [("pred", int(sizes[j]), int(on_event[j]), np.nan, np.nan) for j in range(1, n_pr + 1)
                 if on_event[j] > 0 or on_ignored[j] == 0]
    return rows


def tile_summary(score, gt_mask, edges, threshold):
    """Everything event_metrics.py keeps of one tile: event rows at `threshold` (called loss if
    score >= threshold; NaN = no score, never loss) and the (histogram, totals) of the scores."""
    from forestloss.baselines import histogram
    s = np.nan_to_num(score.astype(np.float64), nan=-np.inf)
    return tile_events(s >= threshold, gt_mask, s), histogram(score, gt_mask, edges)
