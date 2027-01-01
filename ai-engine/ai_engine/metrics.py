"""Binary evaluation metrics and validation-only threshold selection.

All metrics are computed for the positive class ``1`` (scam).  ``pr_auc`` is
the average precision score (scikit-learn ``average_precision_score``), the
standard summary of the precision-recall curve.  Threshold selection only ever
looks at validation data; test evaluation is a separate call made after the
threshold is frozen.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_TARGET_RECALL = 0.85
BASELINE_THRESHOLD = 0.5


def threshold_grid() -> list[float]:
    """Deterministic threshold candidates from 0.05 to 0.95 in 0.01 steps."""
    return [round(float(value), 2) for value in np.arange(0.05, 0.951, 0.01)]


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def binary_metrics(
    y_true: Sequence[int] | np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute the full metric set at a fixed threshold.

    Output is JSON-serialisable and contains no raw message text.
    """
    truth = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if truth.shape[0] != probs.shape[0]:
        raise ValueError("y_true and probabilities must have the same length")
    if truth.size and not np.all(np.isfinite(probs)):
        raise ValueError("probabilities must be finite")
    if not (0.0 < float(threshold) < 1.0):
        raise ValueError("threshold must be strictly between 0 and 1")

    predictions = (probs >= float(threshold)).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(truth, predictions, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    positives = int(truth.sum())
    negatives = int(truth.size - positives)

    both_classes = positives > 0 and negatives > 0
    roc_auc = round(float(roc_auc_score(truth, probs)), 6) if both_classes else None
    pr_auc = (
        round(float(average_precision_score(truth, probs)), 6) if positives > 0 else None
    )

    return {
        "threshold": float(threshold),
        "rows": int(truth.size),
        "actual_positive_rate": _rate(positives, int(truth.size)),
        "predicted_positive_rate": _rate(tp + fp, int(truth.size)),
        "accuracy": round(float(accuracy_score(truth, predictions)), 6) if truth.size else 0.0,
        "precision": round(float(precision_score(truth, predictions, zero_division=0)), 6),
        "recall": round(float(recall_score(truth, predictions, zero_division=0)), 6),
        "f1": round(float(f1_score(truth, predictions, zero_division=0)), 6),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "pr_auc_method": "average_precision_score",
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "layout": [[tn, fp], [fn, tp]],
            "layout_labels": [["TN", "FP"], ["FN", "TP"]],
        },
        "false_positive_rate": _rate(fp, fp + tn),
        "false_negative_rate": _rate(fn, fn + tp),
        "true_positive_rate": _rate(tp, fn + tp),
        "true_negative_rate": _rate(tn, fp + tn),
    }


def select_threshold(
    y_true: Sequence[int] | np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    *,
    target_recall: float = DEFAULT_TARGET_RECALL,
    candidates: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Choose an operating threshold using validation data only.

    Rule: among thresholds with validation recall >= ``target_recall``, choose
    the **highest** threshold (fewest false positives / lowest FPR).  If no
    candidate reaches the recall target, fall back to the threshold with the
    highest F1 (tie-break: higher precision, then higher threshold).  The
    validation metrics at the default 0.5 are always reported for comparison.
    """
    if not (0.0 < target_recall <= 1.0):
        raise ValueError("target_recall must be in (0, 1]")
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    truth = np.asarray(y_true, dtype=np.int64).reshape(-1)
    grid = [float(t) for t in (candidates if candidates is not None else threshold_grid())]
    grid = sorted({t for t in grid if 0.0 < t < 1.0} | {BASELINE_THRESHOLD})

    rows: list[dict[str, Any]] = []
    for threshold in grid:
        metrics = binary_metrics(truth, probs, threshold)
        rows.append(
            {
                "threshold": threshold,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "false_positive_rate": metrics["false_positive_rate"],
                "false_negative_rate": metrics["false_negative_rate"],
                "tp": metrics["confusion_matrix"]["tp"],
                "fp": metrics["confusion_matrix"]["fp"],
                "fn": metrics["confusion_matrix"]["fn"],
                "tn": metrics["confusion_matrix"]["tn"],
                "meets_target_recall": bool(metrics["recall"] >= target_recall),
            }
        )

    feasible = [row for row in rows if row["meets_target_recall"]]
    fallback_used = False
    if feasible:
        chosen_row = max(feasible, key=lambda row: row["threshold"])
        rule = (
            f"Highest threshold on the 0.05-0.95 grid whose validation recall is at least "
            f"{target_recall:.2f} (catches at least {target_recall * 100:.0f}% of validation "
            "scams while minimising false positives)."
        )
    else:
        fallback_used = True
        chosen_row = max(
            rows, key=lambda row: (row["f1"], row["precision"], row["threshold"])
        )
        rule = (
            f"No threshold reached validation recall {target_recall:.2f}; fell back to the "
            "threshold with the highest validation F1 (tie-break: precision, then threshold)."
        )

    chosen_threshold = float(chosen_row["threshold"])
    for row in rows:
        row["chosen"] = row["threshold"] == chosen_threshold

    return {
        "rule": rule,
        "target_recall": float(target_recall),
        "fallback_used": fallback_used,
        "chosen_threshold": chosen_threshold,
        "feasible_threshold_count": len(feasible),
        "baseline_threshold_0_5": binary_metrics(truth, probs, BASELINE_THRESHOLD),
        "chosen_metrics": binary_metrics(truth, probs, chosen_threshold),
        "table": rows,
        "selection_data": "validation split only",
    }


def metrics_by_group(
    y_true: Sequence[int] | np.ndarray,
    probabilities: Sequence[float] | np.ndarray,
    groups: Sequence[str],
    threshold: float,
) -> dict[str, dict[str, Any]]:
    """Compute binary metrics separately for each non-empty group value."""
    truth = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    labels = np.asarray([str(g) for g in groups], dtype=object).reshape(-1)
    if not (truth.shape[0] == probs.shape[0] == labels.shape[0]):
        raise ValueError("y_true, probabilities and groups must have the same length")
    result: dict[str, dict[str, Any]] = {}
    for group in sorted(set(labels.tolist())):
        mask = labels == group
        result[group] = binary_metrics(truth[mask], probs[mask], threshold)
    return result
