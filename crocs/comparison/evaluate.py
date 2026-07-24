"""Unified evaluation for comparison experiments.

All metrics computed at global pixel level (not per-patch averaged) to avoid
class-imbalance distortion. Matches CroCS test.py convention.
"""

import numpy as np


def _binarize(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert prediction and ground truth to uint8 binary arrays."""
    return (pred > 0.5).astype(np.uint8), (gt > 0).astype(np.uint8)


def _metrics_from_counts(tp: int, fp: int, fn: int, tn: int) -> dict[str, float]:
    """Compute Precision, Recall, F1, IoU, OA from confusion matrix counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
    oa = (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou, "oa": oa}


def compute_metrics(
    change_pred: np.ndarray,
    change_gt: np.ndarray,
) -> dict[str, float]:
    """Compute Precision, Recall, F1, IoU, OA for a single change map.

    Args:
        change_pred: (H, W) bool or float [0,1] — >0.5 treated as change.
        change_gt:   (H, W) bool or int {0,1}.

    Returns:
        dict with keys: precision, recall, f1, iou, oa.
    """
    pred_bin, gt_bin = _binarize(change_pred, change_gt)
    tp = int((pred_bin & gt_bin).sum())
    fp = int((pred_bin & (1 - gt_bin)).sum())
    fn = int(((1 - pred_bin) & gt_bin).sum())
    tn = int(((1 - pred_bin) & (1 - gt_bin)).sum())
    return _metrics_from_counts(tp, fp, fn, tn)


class MetricsAccumulator:
    """Accumulate per-patch confusion matrix stats for global-level metrics."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, change_pred: np.ndarray, change_gt: np.ndarray):
        pred_bin, gt_bin = _binarize(change_pred, change_gt)
        self.tp += int((pred_bin & gt_bin).sum())
        self.fp += int((pred_bin & (1 - gt_bin)).sum())
        self.fn += int(((1 - pred_bin) & gt_bin).sum())
        self.tn += int(((1 - pred_bin) & (1 - gt_bin)).sum())

    def compute(self) -> dict[str, float]:
        return _metrics_from_counts(self.tp, self.fp, self.fn, self.tn)


def format_metrics_table(results: dict[str, dict[str, float]]) -> str:
    """Format a Markdown comparison table.

    Args:
        results: {method_name: {precision, recall, f1, iou, oa}}

    Returns:
        Markdown string.
    """
    header = "| Method | Prec | Rec | F1 | IoU | OA |"
    sep = "|--------|------|-----|----|-----|----|"
    rows = []
    for name in sorted(results.keys()):
        m = results[name]
        rows.append(
            f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | "
            f"{m['f1']:.4f} | {m['iou']:.4f} | {m['oa']:.4f} |"
        )
    return "\n".join([header, sep] + rows)
