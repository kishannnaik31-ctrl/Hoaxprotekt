"""Tests for evaluation metrics and validation-only threshold selection."""
from __future__ import annotations

import math

import numpy as np
import pytest

from ai_engine.metrics import (
    BASELINE_THRESHOLD,
    binary_metrics,
    metrics_by_group,
    select_threshold,
    threshold_grid,
)


def test_threshold_grid_is_deterministic_and_bounded() -> None:
    grid = threshold_grid()
    assert grid == [round(0.05 + 0.01 * i, 2) for i in range(91)]
    assert grid[0] == 0.05 and grid[-1] == 0.95
    assert len(grid) == 91
    assert all(0.0 < value < 1.0 for value in grid)


def test_binary_metrics_known_confusion_matrix() -> None:
    # Threshold 0.5: scores -> predictions: 1, 1, 0, 0, 1, 0
    y_true = [1, 0, 1, 0, 1, 0]
    probs = [0.9, 0.8, 0.4, 0.3, 0.6, 0.1]
    metrics = binary_metrics(y_true, probs, 0.5)
    cm = metrics["confusion_matrix"]
    assert (cm["tn"], cm["fp"], cm["fn"], cm["tp"]) == (2, 1, 1, 2)
    assert cm["layout"] == [[2, 1], [1, 2]]
    assert cm["layout_labels"] == [["TN", "FP"], ["FN", "TP"]]
    assert metrics["rows"] == 6
    assert metrics["threshold"] == 0.5
    assert metrics["actual_positive_rate"] == 0.5
    assert metrics["predicted_positive_rate"] == 0.5
    assert metrics["accuracy"] == pytest.approx(4 / 6, abs=1e-6)
    assert metrics["precision"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["recall"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["f1"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["true_positive_rate"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["true_negative_rate"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["false_positive_rate"] == pytest.approx(1 / 3, abs=1e-6)
    assert metrics["false_negative_rate"] == pytest.approx(1 / 3, abs=1e-6)
    # Positives 0.9/0.4/0.6 beat 3/2/2 of the 3 negatives -> 7/9.
    assert metrics["roc_auc"] == pytest.approx(7 / 9, abs=1e-6)
    # Average precision = (1/3)*1 + (1/3)*(2/3) + (1/3)*(3/4) = 29/36.
    assert metrics["pr_auc"] == pytest.approx(29 / 36, abs=1e-6)
    assert metrics["pr_auc_method"] == "average_precision_score"
    # Result must be JSON-serialisable with no NaN.
    assert math.isfinite(metrics["accuracy"])


def test_threshold_comparison_is_inclusive() -> None:
    metrics_at = binary_metrics([1, 0], [0.5, 0.5], 0.5)
    assert metrics_at["confusion_matrix"]["tp"] == 1
    assert metrics_at["confusion_matrix"]["fp"] == 1
    metrics_below = binary_metrics([1, 0], [0.499999, 0.499999], 0.5)
    assert metrics_below["confusion_matrix"]["tp"] == 0
    assert metrics_below["confusion_matrix"]["tn"] == 1


def test_metrics_with_no_predicted_positives_and_single_class_groups() -> None:
    metrics = binary_metrics([0, 1, 0, 1], [0.1, 0.2, 0.3, 0.2], 0.9)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0
    assert metrics["confusion_matrix"]["tn"] == 2
    assert metrics["confusion_matrix"]["fn"] == 2
    assert metrics["roc_auc"] == 0.5
    # Single-class group: ROC-AUC undefined -> None, PR-AUC defined only with positives.
    negatives_only = binary_metrics([0, 0, 0], [0.1, 0.2, 0.3], 0.5)
    assert negatives_only["roc_auc"] is None
    assert negatives_only["pr_auc"] is None
    assert negatives_only["recall"] == 0.0
    positives_only = binary_metrics([1, 1], [0.6, 0.7], 0.5)
    assert positives_only["roc_auc"] is None
    assert positives_only["pr_auc"] == 1.0
    assert positives_only["recall"] == 1.0


def test_select_threshold_maximises_threshold_at_target_recall() -> None:
    y_val = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
    # Positives: 0.90, 0.80, 0.70, 0.30. Latest threshold catching 100% recall is 0.30.
    probs = [0.90, 0.80, 0.70, 0.30, 0.20, 0.10, 0.05, 0.04, 0.03, 0.02]
    result = select_threshold(y_val, probs, target_recall=1.0)
    assert result["chosen_threshold"] == 0.30
    assert result["fallback_used"] is False
    assert result["selection_data"] == "validation split only"
    assert 0.5 in [row["threshold"] for row in result["table"]]
    assert 1.0 not in [row["threshold"] for row in result["table"]]
    assert result["chosen_metrics"]["recall"] == 1.0
    assert result["chosen_metrics"]["false_positive_rate"] == 0.0
    assert result["baseline_threshold_0_5"]["confusion_matrix"]["fn"] == 1
    chosen_rows = [row for row in result["table"] if row["chosen"]]
    assert len(chosen_rows) == 1 and chosen_rows[0]["threshold"] == 0.30
    assert all(row["meets_target_recall"] is (row["recall"] >= 1.0) for row in result["table"])


def test_select_threshold_achieves_target_recall_while_limiting_fpr() -> None:
    y_val = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    # Positives: 0.95, 0.90, 0.85, 0.80, 0.80; negatives include 0.80 and 0.60.
    probs = [0.95, 0.90, 0.85, 0.80, 0.80, 0.80, 0.60, 0.20, 0.10, 0.05]
    result = select_threshold(y_val, probs, target_recall=0.8)
    # Target needs at least 4/5 positives. At 0.85, recall is 3/5 (0.6) -> too low.
    # At 0.80, all 5 positives are caught -> 0.80 is the highest feasible threshold.
    assert result["chosen_threshold"] == 0.80
    assert result["fallback_used"] is False
    assert result["chosen_metrics"]["recall"] == 1.0
    assert result["feasible_threshold_count"] > 0


def test_select_threshold_falls_back_to_best_f1_when_recall_unreachable() -> None:
    y_val = [1, 1, 0, 0]
    probs = [0.04, 0.03, 0.02, 0.01]
    result = select_threshold(y_val, probs, target_recall=0.9)
    assert result["fallback_used"] is True
    assert "No threshold reached validation recall" in result["rule"]
    # Every threshold catches 0 positives; F1 ties at 0. Tie-break picks highest threshold.
    assert result["chosen_threshold"] == 0.95
    assert result["chosen_metrics"]["f1"] == 0.0
    # At threshold 0.5 baseline still in the table.
    assert any(row["threshold"] == BASELINE_THRESHOLD for row in result["table"])


def test_select_threshold_custom_candidates_and_table_fields() -> None:
    y_val = [1, 0, 1, 0]
    probs = [0.9, 0.7, 0.6, 0.1]
    result = select_threshold(y_val, probs, target_recall=1.0, candidates=[0.25, 0.55, 0.65])
    assert sorted(row["threshold"] for row in result["table"]) == [0.25, 0.5, 0.55, 0.65]
    assert result["chosen_threshold"] == 0.55
    expected_fields = {
        "threshold", "accuracy", "precision", "recall", "f1", "false_positive_rate",
        "false_negative_rate", "tp", "fp", "fn", "tn", "meets_target_recall", "chosen",
    }
    for row in result["table"]:
        assert set(row) == expected_fields


def test_metrics_by_group_splits_metrics_per_group() -> None:
    y = [1, 0, 1, 0, 1, 0]
    probs = [0.9, 0.1, 0.8, 0.4, 0.3, 0.2]
    groups = ["sms", "sms", "job", "job", "sms", "job"]
    result = metrics_by_group(y, probs, groups, 0.5)
    assert set(result) == {"job", "sms"}
    assert result["sms"]["rows"] == 3
    assert result["sms"]["confusion_matrix"]["tp"] == 1
    assert result["sms"]["confusion_matrix"]["fn"] == 1
    assert result["sms"]["confusion_matrix"]["tn"] == 1
    assert result["sms"]["confusion_matrix"]["fp"] == 0
    assert result["job"]["rows"] == 3
    assert result["job"]["confusion_matrix"]["tp"] == 1
    assert result["job"]["confusion_matrix"]["tn"] == 2
    assert result["job"]["confusion_matrix"]["fn"] == 0


def test_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="same length"):
        binary_metrics([1, 0], [0.5], 0.5)
    with pytest.raises(ValueError, match="finite"):
        binary_metrics([1, 0], [float("nan"), 0.5], 0.5)
    for bad_threshold in (0.0, 1.0, -0.5, 2.0, float("nan")):
        with pytest.raises(ValueError, match="threshold"):
            binary_metrics([1, 0], [0.5, 0.5], bad_threshold)
    for bad_target in (0.0, -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="target_recall"):
            select_threshold([1, 0], [0.5, 0.5], target_recall=bad_target)
    with pytest.raises(ValueError, match="same length"):
        metrics_by_group([1, 0], [0.5, 0.5], ["a"], 0.5)
    # Numpy array inputs work and probabilities are not modified.
    probs = np.array([0.9, 0.1], dtype=np.float32)
    before = probs.copy()
    result = binary_metrics(np.array([1, 0]), probs, 0.5)
    assert result["accuracy"] == 1.0
    assert np.array_equal(probs, before)
