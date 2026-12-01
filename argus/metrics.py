import torch
import numpy as np


def binary_metrics(preds, targets, threshold=0.5):
    if isinstance(preds, torch.Tensor):
        p = preds.detach().float().cpu().numpy().reshape(-1).astype(np.float64)
    else:
        p = np.asarray(preds, dtype=np.float64).reshape(-1)

    if isinstance(targets, torch.Tensor):
        y = targets.detach().float().cpu().numpy().reshape(-1).astype(np.float64)
    else:
        y = np.asarray(targets, dtype=np.float64).reshape(-1)

    if p.shape[0] != y.shape[0]:
        raise ValueError(f"Shape mismatch in binary_metrics: preds={p.shape[0]}, targets={y.shape[0]}")
    if p.size == 0:
        raise ValueError("binary_metrics received empty predictions/targets")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(y))):
        raise ValueError("binary_metrics received non-finite (NaN or Inf) values")

    p_bin = (p >= threshold).astype(np.int64)
    y_int = (y > 0.5).astype(np.int64)

    tp = int(((p_bin == 1) & (y_int == 1)).sum())
    fp = int(((p_bin == 1) & (y_int == 0)).sum())
    fn = int(((p_bin == 0) & (y_int == 1)).sum())
    tn = int(((p_bin == 0) & (y_int == 0)).sum())

    total = max(len(y_int), 1)
    acc = (tp + tn) / total
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * (prec * rec) / max(prec + rec, 1e-8)

    n_pos = int(y_int.sum())
    n_neg = int(len(y_int) - n_pos)

    if n_pos == 0 or n_neg == 0:
        auc_roc = 0.5
        ap = float(n_pos > 0)
    else:
        order = np.argsort(-p, kind='mergesort')
        p_sorted = p[order]
        y_sorted = y_int[order]

        # Group tied scores at unique descending thresholds
        distinct_idx = np.where(np.diff(p_sorted))[0]
        threshold_idxs = np.r_[distinct_idx, len(y_sorted) - 1]

        tps = np.cumsum(y_sorted)[threshold_idxs]
        fps = (1 + threshold_idxs) - tps

        tpr = np.r_[0.0, tps / n_pos]
        fpr = np.r_[0.0, fps / n_neg]
        trapz_fn = getattr(np, 'trapezoid', getattr(np, 'trapz', None))
        auc_roc = float(trapz_fn(tpr, fpr)) if trapz_fn else 0.5

        recalls = tps / n_pos
        precisions = tps / np.maximum(tps + fps, 1)
        recalls_prev = np.r_[0.0, recalls[:-1]]
        ap = float(np.sum((recalls - recalls_prev) * precisions))

    return {
        'accuracy': round(float(acc), 4),
        'precision': round(float(prec), 4),
        'recall': round(float(rec), 4),
        'f1': round(float(f1), 4),
        'auc_roc': round(float(auc_roc), 4),
        'average_precision': round(float(ap), 4),
    }
