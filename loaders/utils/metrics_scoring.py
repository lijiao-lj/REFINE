"""Leakage-free thresholding and evaluation metrics for M3T-HG V25.7."""
from __future__ import annotations

import warnings
import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)

try:
    from vus.metrics import get_metrics as _vus_get_metrics
except Exception:
    _vus_get_metrics = None

SCORING_BUILD_TAG = "M3T_HG_V25_6_CAUSAL_HG_OPERATOR_20260826"


def _safe_array(x):
    return np.nan_to_num(np.asarray(x, dtype=np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)


def fit_conformal_threshold(normal_scores, alpha: float = 0.02):
    """Finite-sample one-sided conformal threshold from normal scores only."""
    s = _safe_array(normal_scores)
    s = np.sort(s[np.isfinite(s)])
    alpha = float(np.clip(alpha, 1e-4, 0.25))
    if s.size == 0:
        return {"threshold": 1.0, "source": "empty_conformal_fallback", "alpha": alpha, "n": 0}
    n = int(s.size)
    rank = min(max(int(np.ceil((n + 1) * (1.0 - alpha))), 1), n)
    return {
        "threshold": float(s[rank - 1]),
        "source": "normal_conformal_pvalue",
        "alpha": alpha,
        "n": n,
        "rank": rank,
        "normal_scores_sorted": s.astype(np.float32).tolist(),
        "normal_score_median": float(np.median(s)),
        "normal_score_mad": float(np.median(np.abs(s - np.median(s)))),
        "normal_score_q95": float(np.quantile(s, 0.95)),
        "normal_score_q99": float(np.quantile(s, 0.99)),
    }


def best_point_f1(scores, labels):
    s = _safe_array(scores)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int64)
    if s.size == 0 or np.unique(y).size < 2:
        return 0.0, float(np.median(s)) if s.size else 0.5
    precision, recall, thresholds = precision_recall_curve(y, s)
    f1 = 2.0 * precision * recall / (precision + recall + 1e-12)
    idx = int(np.nanargmax(f1))
    thr = float(thresholds[min(idx, thresholds.size - 1)]) if thresholds.size else float(np.median(s))
    return float(f1[idx]), thr


def calculate_vus_metrics(scores, labels, windowSize=100):
    """Call the official VUS implementation with explicit numerical diagnostics.

    V25.7 never pads already point-aligned scores: score and label arrays are
    required to have identical length before this function is called.
    """
    if _vus_get_metrics is None:
        warnings.warn("VUS metric unavailable: import 'vus.metrics.get_metrics' failed")
        return np.nan, np.nan
    s = _safe_array(scores)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int64)
    if s.size == 0 or y.size == 0 or s.size != y.size or np.unique(y).size < 2:
        return np.nan, np.nan
    lo, hi = float(s.min()), float(s.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        warnings.warn(f"VUS undefined for degenerate scores: min={lo} max={hi} n={s.size}")
        return np.nan, np.nan
    sn = np.clip((s - lo) / (hi - lo), 0.0, 1.0)
    ws = max(1, min(int(windowSize), max(1, s.size - 1)))

    errors = []
    for metric in ("vus", "all"):
        try:
            result = _vus_get_metrics(sn, y, metric=metric, version="opt", slidingWindow=ws)
            vr = float(result.get("VUS_ROC", np.nan))
            vp = float(result.get("VUS_PR", np.nan))
            if np.isfinite(vr) and np.isfinite(vp):
                return vr, vp
            errors.append(f"metric={metric} returned VUS_ROC={vr} VUS_PR={vp}")
        except TypeError:
            # Compatibility with older local VUS versions lacking ``version``.
            try:
                result = _vus_get_metrics(sn, y, metric=metric, slidingWindow=ws)
                vr = float(result.get("VUS_ROC", np.nan))
                vp = float(result.get("VUS_PR", np.nan))
                if np.isfinite(vr) and np.isfinite(vp):
                    return vr, vp
                errors.append(f"legacy metric={metric} returned VUS_ROC={vr} VUS_PR={vp}")
            except Exception as exc:
                errors.append(f"legacy metric={metric}: {type(exc).__name__}: {exc}")
        except Exception as exc:
            errors.append(f"metric={metric}: {type(exc).__name__}: {exc}")

    warnings.warn(
        "VUS metric failed/nonfinite; "
        f"n={s.size} positives={int(y.sum())} unique_scores={np.unique(sn).size} "
        f"window={ws}; " + " | ".join(errors)
    )
    return np.nan, np.nan


def evidence_diagnostics(point_evidence, labels, names=None, window_size: int = 100, compute_vus: bool = True):
    e = np.asarray(point_evidence, dtype=np.float64)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int64)
    if e.ndim != 2 or e.shape[0] == 0:
        return {}
    n = min(e.shape[0], y.size)
    e, y = e[:n], y[:n]
    names = names or [f"e{i}" for i in range(e.shape[1])]
    out = {}
    for i, name in enumerate(names[:e.shape[1]]):
        s = _safe_array(e[:, i])
        roc = float(roc_auc_score(y, s)) if np.unique(y).size >= 2 else np.nan
        pr = float(average_precision_score(y, s)) if np.unique(y).size >= 2 else np.nan
        vr, vp = calculate_vus_metrics(s, y, windowSize=window_size) if compute_vus else (np.nan, np.nan)
        out[str(name)] = {"roc_auc": roc, "pr_auc": pr, "vus_roc": vr, "vus_pr": vp}
    return out


def _point_adjust_predictions(pred, labels):
    p = np.asarray(pred, dtype=np.int64).reshape(-1).copy()
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int64)
    n = min(p.size, y.size)
    p, y = p[:n], y[:n]
    i = 0
    while i < n:
        if y[i] == 0:
            i += 1
            continue
        j = i + 1
        while j < n and y[j] == 1:
            j += 1
        if p[i:j].any():
            p[i:j] = 1
        i = j
    return p


def evaluate_scores(scores, labels, threshold: float, window_size: int = 100, predictions=None):
    s = _safe_array(scores)
    y = (np.asarray(labels).reshape(-1) > 0).astype(np.int64)
    n = min(s.size, y.size)
    s, y = s[:n], y[:n]
    pred = ((s >= float(threshold)) if predictions is None else (np.asarray(predictions).reshape(-1)[:n] > 0)).astype(np.int64)
    pa_pred = _point_adjust_predictions(pred, y)
    out = {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "accuracy": float(accuracy_score(y, pred)),
        "pred_ratio": float(pred.mean()) if pred.size else 0.0,
        "anomaly_ratio": float(y.mean()) if y.size else 0.0,
        "pa_precision": float(precision_score(y, pa_pred, zero_division=0)),
        "pa_recall": float(recall_score(y, pa_pred, zero_division=0)),
        "pa_f1": float(f1_score(y, pa_pred, zero_division=0)),
    }
    if np.unique(y).size >= 2:
        out["roc_auc"] = float(roc_auc_score(y, s))
        out["pr_auc"] = float(average_precision_score(y, s))
        out["best_f1"], out["best_f1_threshold_reference_only"] = best_point_f1(s, y)
    else:
        out.update({"roc_auc": np.nan, "pr_auc": np.nan, "best_f1": np.nan, "best_f1_threshold_reference_only": np.nan})
    out["vus_roc"], out["vus_pr"] = calculate_vus_metrics(s, y, windowSize=window_size)
    return out
