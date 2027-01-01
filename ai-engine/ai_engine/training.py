"""Phase 2 training, validation, test evaluation, export and reload verification.

Order of operations (enforced in :func:`run_training`):

1. **Dataset approval gate** - ``docs/dataset_approval.json`` must record
   ``approved: true`` for this dataset and quality report, otherwise
   :class:`DatasetApprovalError` is raised before any data is read or output is
   written.  There is no bypass flag.
2. Verify the processed dataset, then extract ``hoaxprotekt-hash-v1`` features
   for train/validation/test separately (never merged, never resampled).
3. Compute class weights from the **train split only**.
4. Train candidate models (learning rate 0.01 and 0.001, seed 42, batch 64,
   max 30 epochs, early stopping patience 3 on ``val_loss``) and pick the
   candidate with the best validation loss.
5. Tune the decision threshold on **validation only**; freeze it.
6. Evaluate the **test split once** with the frozen threshold.
7. Export the canonical JSON bundle, reload it into a fresh Keras model, and
   compare predictions on the same test inputs (tolerance 1e-5).
8. Write outputs only after all computations succeed.  Reports contain counts,
   metrics and bundle metadata; they never contain dataset message text.

Nothing is written unless training completes; a blocked or failed run creates
no output directory.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .approval import DEFAULT_APPROVAL_PATH, require_dataset_approval, sha256_file
from .bundle import (
    DEFAULT_THRESHOLD,
    classify_probability,
    load_bundle,
    predict_probability_matrix,
    save_bundle,
    validate_bundle,
)
from .datasets import load_processed_splits, verify_processed_dataset
from .errors import DatasetApprovalError, TrainingError
from .features import FEATURE_DIM, FEATURE_SPEC_VERSION, extract_feature_matrix
from .metrics import (
    BASELINE_THRESHOLD,
    DEFAULT_TARGET_RECALL,
    binary_metrics,
    metrics_by_group,
    select_threshold,
)
from .model import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    EXPECTED_PARAMETER_COUNT,
    LEARNING_RATE_CANDIDATES,
    MAX_EPOCHS,
    RANDOM_SEED,
    assert_model_architecture,
    build_model,
    export_weights_to_bundle,
    load_bundle_for_inference,
    predict_probabilities,
    set_global_seed,
    tensorflow_available,
)
from .sanity_examples import SYNTHETIC_SANITY_NOTE, run_sanity_predictions

REPORT_SCHEMA = "hoaxprotekt.training-report-v1"
RELOAD_TOLERANCE = 1e-5
BUNDLE_FILENAME = "model_bundle.json"
REPORT_JSON_FILENAME = "training_report.json"
REPORT_MD_FILENAME = "training_report.md"
THRESHOLD_CSV_FILENAME = "threshold_analysis.csv"
SANITY_FILENAME = "sanity_predictions.json"
TEST_PREDICTIONS_FILENAME = "test_predictions.csv"


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for one reproducible Phase 2 training run."""

    dataset_dir: Path = Path("dataset/processed/merged")
    output_dir: Path = Path("artifacts/phase2")
    approval_path: Path = DEFAULT_APPROVAL_PATH
    seed: int = RANDOM_SEED
    batch_size: int = BATCH_SIZE
    max_epochs: int = MAX_EPOCHS
    patience: int = EARLY_STOPPING_PATIENCE
    learning_rates: tuple[float, ...] = LEARNING_RATE_CANDIDATES
    target_recall: float = DEFAULT_TARGET_RECALL


@dataclass
class TrainingResult:
    report: dict[str, Any]
    bundle: dict[str, Any]
    files: dict[str, Path] = field(default_factory=dict)


def _json_safe(value: Any) -> Any:
    """Recursively convert NumPy values and non-finite floats for strict JSON."""
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _environment_info() -> dict[str, str]:
    import pandas as pd
    import sklearn

    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    if tensorflow_available():
        import tensorflow as tf  # type: ignore

        info["tensorflow"] = str(getattr(tf, "__version__", "unknown"))
        try:
            info["keras"] = str(tf.keras.__version__)
        except Exception:  # pragma: no cover
            info["keras"] = "unknown"
    else:
        info["tensorflow"] = "not installed"
        info["keras"] = "not installed"
    return info


def _train_candidate(
    *,
    learning_rate: float,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weight: dict[int, float],
    config: TrainingConfig,
):
    """Train one candidate with early stopping; return model, history and summary."""
    import tensorflow as tf  # type: ignore

    set_global_seed(config.seed)
    model = build_model(learning_rate=learning_rate)
    assert_model_architecture(model)

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.patience,
        restore_best_weights=True,
        mode="min",
        verbose=0,
    )
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=config.max_epochs,
        batch_size=config.batch_size,
        class_weight=class_weight,
        shuffle=True,
        verbose=0,
        callbacks=[early_stopping],
    )
    raw_history = {key: [float(value) for value in values] for key, values in history.history.items()}
    val_losses = raw_history.get("val_loss", [])
    finite_losses = [float(v) for v in val_losses if np.isfinite(v)]
    if finite_losses:
        best_index = int(np.nanargmin(np.asarray(val_losses, dtype=np.float64)))
        best_epoch = best_index + 1
        best_val_loss = float(val_losses[best_index])
    else:
        best_epoch = 0
        best_val_loss = None

    val_prob = predict_probabilities(model, X_val)
    summary = {
        "learning_rate": float(learning_rate),
        "epochs_run": len(raw_history.get("loss", [])),
        "max_epochs": int(config.max_epochs),
        "batch_size": int(config.batch_size),
        "early_stopping_patience": int(config.patience),
        "early_stopped": len(raw_history.get("loss", [])) < int(config.max_epochs),
        "best_epoch": int(best_epoch),
        "best_val_loss": best_val_loss,
        "valid": best_val_loss is not None and np.all(np.isfinite(val_prob)),
        "history": raw_history,
    }
    return model, val_prob, summary


def _check_inference_parity(
    *,
    original_model: Any,
    original_test_prob: np.ndarray,
    bundle: dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> tuple[dict[str, Any], np.ndarray]:
    """Reload the bundle into a fresh model and compare predictions on X_test."""
    reloaded_model, threshold = load_bundle_for_inference(bundle)
    reloaded_prob = predict_probabilities(reloaded_model, X_test)
    bundle_prob = predict_probability_matrix(X_test, bundle)
    reloaded_bundle_prob = predict_probability_matrix(X_test, bundle)
    diff_reload = np.abs(original_test_prob - reloaded_prob)
    diff_bundle = np.abs(reloaded_prob - bundle_prob)
    diff_original_vs_bundle = np.abs(original_test_prob - bundle_prob)
    thresholds = float(threshold)
    labels_original = (original_test_prob >= thresholds).astype(np.int64)
    labels_reloaded = (reloaded_prob >= thresholds).astype(np.int64)
    labels_bundle = (bundle_prob >= thresholds).astype(np.int64)
    max_reload = float(diff_reload.max()) if diff_reload.size else 0.0
    max_bundle = float(diff_bundle.max()) if diff_bundle.size else 0.0
    max_orig_bundle = float(diff_original_vs_bundle.max()) if diff_original_vs_bundle.size else 0.0
    verification = {
        "tolerance": RELOAD_TOLERANCE,
        "reload_inference_rows": int(X_test.shape[0]),
        "max_abs_probability_diff_original_vs_reloaded": max_reload,
        "max_abs_probability_diff_reloaded_vs_bundle_reference": max_bundle,
        "max_abs_probability_diff_original_vs_bundle_reference": max_orig_bundle,
        "mean_abs_probability_diff_original_vs_reloaded": (
            float(diff_reload.mean()) if diff_reload.size else 0.0
        ),
        "classification_label_mismatches_original_vs_reloaded": int(
            (labels_original != labels_reloaded).sum()
        ),
        "classification_label_mismatches_reloaded_vs_bundle_reference": int(
            (labels_reloaded != labels_bundle).sum()
        ),
        "reloaded_threshold": thresholds,
        "all_finite": bool(np.all(np.isfinite(reloaded_prob))),
        "passed": bool(
            max_reload <= RELOAD_TOLERANCE
            and max_bundle <= RELOAD_TOLERANCE
            and np.all(np.isfinite(reloaded_prob))
            and np.all(np.isfinite(bundle_prob))
        ),
    }
    # Silence unused capture but keep the reference for clarity in callers.
    _ = reloaded_bundle_prob
    _ = y_test
    return verification, reloaded_prob


def _write_threshold_csv(path: Path, table: Sequence[dict[str, Any]]) -> None:
    if not table:
        return
    fieldnames = list(table[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in table:
            writer.writerow(row)


def _write_test_predictions(
    path: Path,
    *,
    record_ids: Sequence[str],
    categories: Sequence[str],
    sources: Sequence[str],
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["record_id", "true_label", "probability", "predicted_label", "category", "source"]
        )
        for record_id, category, source, truth, probability in zip(
            record_ids, categories, sources, y_true, probabilities
        ):
            writer.writerow(
                [
                    record_id,
                    int(truth),
                    f"{float(probability):.10f}",
                    classify_probability(float(probability), threshold),
                    category,
                    source,
                ]
            )


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _metrics_row(label: str, metrics: dict[str, Any]) -> str:
    cm = metrics["confusion_matrix"]
    return (
        f"| {label} | {_fmt(metrics['accuracy'])} | {_fmt(metrics['precision'])} | "
        f"{_fmt(metrics['recall'])} | {_fmt(metrics['f1'])} | {_fmt(metrics['roc_auc'])} | "
        f"{_fmt(metrics['pr_auc'])} | {_fmt(metrics['false_positive_rate'])} | "
        f"{_fmt(metrics['false_negative_rate'])} | "
        f"TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']} |"
    )


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a human-readable Markdown version of the training report."""
    env = report["environment"]
    dataset = report["dataset"]
    lines: list[str] = [
        "# Hoaxprotekt Phase 2 Training Report",
        "",
        "- **Status:** completed (canonical bundle exported and reload-verified)",
        "- **Feature spec:** `hoaxprotekt-hash-v1` (2048 dimensions, float32)",
        "- **Model:** logistic regression `Input(features[2048]) -> Dense(1, sigmoid, name=logit)`",
        "- **Screening signal only:** model output is not proof that an offer is fraudulent.",
        "",
        "## Environment",
        "",
        "| Item | Value |",
        "| --- | --- |",
    ]
    for key in ("python", "tensorflow", "keras", "numpy", "pandas", "scikit_learn", "platform"):
        lines.append(f"| {key} | {env.get(key, 'n/a')} |")

    approval = report["approval"]
    lines.extend(
        [
            "",
            "## Dataset approval",
            "",
            f"- **approved_by:** {approval.get('approved_by')}",
            f"- **approved_at:** {approval.get('approved_at')}",
            f"- **dataset:** `{approval.get('dataset')}`",
            f"- **quality_report_sha256:** `{approval.get('quality_report_sha256')}`",
            f"- **scope:** {approval.get('scope', '')}",
            "",
            "## Dataset splits",
            "",
            "| Split | Rows | Label 0 (legitimate) | Label 1 (scam) | Positive rate | Categories |",
            "| --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for split in ("train", "val", "test"):
        info = dataset["splits"][split]
        cats = ", ".join(f"{k}={v}" for k, v in info.get("category_counts", {}).items())
        lines.append(
            f"| {split} | {info['rows']} | {info['label_counts'].get('0', 0)} | "
            f"{info['label_counts'].get('1', 0)} | {_fmt(info.get('positive_rate'))} | {cats} |"
        )
    lines.extend(
        [
            "",
            f"- **Total rows:** {dataset['total_rows']}",
            f"- **Dataset dir:** `{dataset['dataset_dir']}`",
            f"- **Quality report SHA-256:** `{dataset['quality_report_sha256']}`",
            "- **Duplicate leakage between splits:** none detected",
            "- Labels are source-provided and **not validated** by the AI engine.",
            "",
            "## Feature extraction and training",
            "",
            f"- **Feature spec:** `{report['feature_extraction']['feature_spec_version']}` "
            f"({report['feature_extraction']['feature_dim']} dims, "
            f"{report['feature_extraction']['dtype']})",
            f"- **Train feature matrix:** {report['feature_extraction']['matrix_shapes']['train']}",
            f"- **Validation feature matrix:** {report['feature_extraction']['matrix_shapes']['val']}",
            f"- **Test feature matrix:** {report['feature_extraction']['matrix_shapes']['test']}",
            f"- **Trainable parameters:** {report['training_config']['expected_parameter_count']} "
            f"(kernel {FEATURE_DIM} + bias 1)",
            f"- **Loss / optimizer:** binary cross-entropy / Adam",
            f"- **Batch size / max epochs / patience:** {report['training_config']['batch_size']} / "
            f"{report['training_config']['max_epochs']} / {report['training_config']['early_stopping_patience']}",
            f"- **Seed:** {report['training_config']['seed']}",
            f"- **Class weights (train split only):** {report['class_weight']['0']:.6f} (label 0), "
            f"{report['class_weight']['1']:.6f} (label 1)",
            "",
            "| Learning rate | Best epoch | Epochs run | Best val loss | Valid |",
            "| ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for candidate in report["candidates"]:
        lines.append(
            f"| {candidate['learning_rate']} | {candidate['best_epoch']} | "
            f"{candidate['epochs_run']} | {_fmt(candidate['best_val_loss'], 6)} | "
            f"{candidate['valid']} |"
        )
    lines.extend(
        [
            "",
            f"- **Selected learning rate:** {report['selected_candidate']['learning_rate']} "
            f"(lowest best validation loss)",
            "",
            "## Validation evaluation",
            "",
            f"Threshold selection data: **validation split only**. Target recall: "
            f"{report['threshold_selection']['target_recall']}.",
            f"**Chosen threshold:** `{report['threshold_selection']['chosen_threshold']}`. "
            f"{report['threshold_selection']['rule']}",
            "",
            "| Evaluation | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR | Confusion |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            _metrics_row("Validation @ 0.5", report["validation"]["at_0_5"]),
            _metrics_row(
                f"Validation @ {report['threshold_selection']['chosen_threshold']}",
                report["validation"]["at_chosen_threshold"],
            ),
            "",
            "## Test evaluation (once, after freezing threshold)",
            "",
            f"Test split evaluated once at the frozen threshold "
            f"`{report['threshold_selection']['chosen_threshold']}`. No test-based threshold tuning.",
            "",
            "| Dataset | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | FNR | Confusion |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            _metrics_row("Test (overall)", report["test"]["overall"]),
        ]
    )
    for group, metrics in report["test"]["by_category"].items():
        lines.append(_metrics_row(f"Test category: {group}", metrics))
    for group, metrics in report["test"]["by_source"].items():
        lines.append(_metrics_row(f"Test source: {group}", metrics))
    lines.extend(
        [
            "",
            "Category notes: categories come from the Phase 1 ingestion (broad `sms` and "
            "`job_posting` only; no internship/course/certification subcategory field exists "
            "in the source datasets, so none was invented).",
            "",
            "## Export and reload verification",
            "",
            f"- **Bundle file:** `{report['bundle_export']['path']}`",
            f"- **Bundle SHA-256:** `{report['bundle_export']['sha256']}`",
            f"- **format / format_version / model_type:** "
            f"`{report['bundle_export']['format']}` / {report['bundle_export']['format_version']} / "
            f"`{report['bundle_export']['model_type']}`",
            f"- **feature_spec_version / feature_dim / dtype:** "
            f"`{report['bundle_export']['feature_spec_version']}` / "
            f"{report['bundle_export']['feature_dim']} / `{report['bundle_export']['dtype']}`",
            f"- **threshold in bundle:** {report['bundle_export']['threshold']}",
            f"- **weights.kernel length:** {report['bundle_export']['kernel_length']}",
            f"- **weights.bias:** {report['bundle_export']['bias']:.10f}",
            f"- **metadata:** round={report['bundle_export']['metadata']['round']}, "
            f"created_by={report['bundle_export']['metadata']['created_by']}",
            "",
            "| Reload check | Result |",
            "| --- | --- |",
            f"| Max abs probability diff, original vs reloaded Keras (test rows) | "
            f"{report['reload_verification']['max_abs_probability_diff_original_vs_reloaded']:.3e} |",
            f"| Max abs probability diff, reloaded Keras vs bundle reference | "
            f"{report['reload_verification']['max_abs_probability_diff_reloaded_vs_bundle_reference']:.3e} |",
            f"| Classification mismatches, original vs reloaded | "
            f"{report['reload_verification']['classification_label_mismatches_original_vs_reloaded']} |",
            f"| Tolerance | {report['reload_verification']['tolerance']:.0e} |",
            f"| Passed | {report['reload_verification']['passed']} |",
            "",
            "## Synthetic sanity predictions",
            "",
            f"**{report['sanity_predictions']['note']}**",
            "",
            "| Example | Input category | Probability | Threshold | Predicted label |",
            "| --- | --- | ---: | ---: | ---: |",
        ]
    )
    for item in report["sanity_predictions"]["examples"]:
        lines.append(
            f"| {item['name']} | {item['category']} | {item['probability']:.6f} | "
            f"{item['threshold']} | {item['label']} |"
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
        ]
    )
    for limitation in report["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def run_training(config: TrainingConfig | None = None) -> TrainingResult:
    """Run the full gated training/evaluation/export pipeline."""
    cfg = config or TrainingConfig()
    dataset_dir = Path(cfg.dataset_dir)
    output_dir = Path(cfg.output_dir)
    approval_path = Path(cfg.approval_path)

    # 1. Approval gate first: no data read, no feature extraction, no output dir.
    approval = require_dataset_approval(dataset_dir, approval_path)

    if not tensorflow_available():
        raise TrainingError(
            "TensorFlow is not installed; install requirements-train.txt or run in Google Colab."
        )
    if not cfg.learning_rates:
        raise TrainingError("At least one learning rate candidate is required")

    # 2. Dataset verification and loading.
    dataset_summary = verify_processed_dataset(dataset_dir)
    frames = load_processed_splits(dataset_dir)

    X: dict[str, np.ndarray] = {}
    y: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        frame = frames[split]
        matrix = extract_feature_matrix(frame["message"].tolist())
        labels = frame["label"].astype(str).astype(np.int64).to_numpy()
        if matrix.shape != (len(frame), FEATURE_DIM):
            raise TrainingError(f"Unexpected feature matrix shape for {split}: {matrix.shape}")
        if matrix.dtype != np.float32:
            raise TrainingError(f"Feature matrix for {split} must be float32")
        if not np.all(np.isfinite(matrix)):
            raise TrainingError(f"Non-finite feature values in {split} split")
        X[split] = matrix
        y[split] = labels

    # 3. Class weights from the train split only.
    from sklearn.utils.class_weight import compute_class_weight

    classes = np.array([0, 1], dtype=np.int64)
    raw_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y["train"])
    class_weight = {int(label): float(weight) for label, weight in zip(classes, raw_weights)}

    # 4. Candidate training with validation-based selection.
    candidates: list[dict[str, Any]] = []
    trained: list[tuple[dict[str, Any], Any, np.ndarray]] = []
    for learning_rate in cfg.learning_rates:
        model, val_prob, summary = _train_candidate(
            learning_rate=float(learning_rate),
            X_train=X["train"],
            y_train=y["train"],
            X_val=X["val"],
            y_val=y["val"],
            class_weight=class_weight,
            config=cfg,
        )
        candidates.append(summary)
        trained.append((summary, model, val_prob))

    valid_candidates = [item for item in trained if item[0]["valid"]]
    if not valid_candidates:
        raise TrainingError("All training candidates produced non-finite validation loss")
    selected_summary, selected_model, selected_val_prob = min(
        valid_candidates,
        key=lambda item: (item[0]["best_val_loss"], item[0]["learning_rate"]),
    )
    selected_lr = float(selected_summary["learning_rate"])

    # 5. Threshold selection on validation only, then frozen.
    threshold_result = select_threshold(
        y["val"], selected_val_prob, target_recall=float(cfg.target_recall)
    )
    chosen_threshold = float(threshold_result["chosen_threshold"])
    val_metrics_at_0_5 = binary_metrics(y["val"], selected_val_prob, BASELINE_THRESHOLD)
    val_metrics_at_threshold = binary_metrics(y["val"], selected_val_prob, chosen_threshold)

    # Freeze the bundle (and threshold) before any test evaluation.
    bundle = export_weights_to_bundle(
        selected_model,
        threshold=chosen_threshold,
        round=0,
        created_by="training",
        notes=(
            "Phase 2 first linear model; features=hoaxprotekt-hash-v1; "
            "threshold selected on validation split"
        ),
    )
    bundle = validate_bundle(bundle)

    # 6. Evaluate the test split exactly once with the frozen threshold.
    test_prob = predict_probabilities(selected_model, X["test"])
    test_metrics = binary_metrics(y["test"], test_prob, chosen_threshold)
    test_frame = frames["test"]
    test_by_category = metrics_by_group(
        y["test"], test_prob, test_frame["category"].tolist(), chosen_threshold
    )
    test_by_source = metrics_by_group(
        y["test"], test_prob, test_frame["source"].tolist(), chosen_threshold
    )

    # 7. Export, reload and verify inference parity on the same test inputs.
    reload_verification, _ = _check_inference_parity(
        original_model=selected_model,
        original_test_prob=test_prob,
        bundle=bundle,
        X_test=X["test"],
        y_test=y["test"],
    )
    if not reload_verification["passed"]:
        raise TrainingError(
            "Reloaded model predictions diverged from the trained model beyond tolerance: "
            f"{reload_verification}"
        )

    # Also confirm the full test probability vectors agree with the reloaded model.
    sanity = run_sanity_predictions(bundle)

    limitations = [
        "Labels are source-provided and were not validated by the AI engine.",
        "The model is a screening signal, not proof that an offer is fraudulent.",
        "Feature spec v1 is ASCII-only; non-Latin text yields few or no tokens.",
        "Category metadata in the processed merged data is only 'sms' and 'job_posting'; "
        "internship/course/certification subcategory metrics are unavailable and were not invented.",
        "The merged dataset is dominated by fake-job postings and has a heavily skewed class "
        "balance; per-source and per-category metrics are reported for this reason.",
        "Synthetic sanity predictions are hand-written examples, not evidence of real-world accuracy.",
        "Federated learning and Chrome extension integration are not part of this training run.",
    ]

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "status": "completed",
        "environment": _environment_info(),
        "approval": {
            "schema": approval.get("schema"),
            "approved_by": approval.get("approved_by"),
            "approved_at": approval.get("approved_at"),
            "dataset": approval.get("dataset"),
            "quality_report_sha256": approval.get("quality_report_sha256"),
            "scope": approval.get("scope", ""),
            "notes": approval.get("notes", ""),
        },
        "dataset": dataset_summary,
        "feature_extraction": {
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "feature_dim": FEATURE_DIM,
            "dtype": "float32",
            "matrix_shapes": {
                split: [int(X[split].shape[0]), int(X[split].shape[1])]
                for split in ("train", "val", "test")
            },
            "matrix_dtypes": {split: str(X[split].dtype) for split in ("train", "val", "test")},
            "replaces_extractor": False,
        },
        "class_weight": {
            "0": class_weight[0],
            "1": class_weight[1],
            "source": "train split only",
            "method": "sklearn compute_class_weight(class_weight='balanced')",
        },
        "training_config": {
            "seed": int(cfg.seed),
            "batch_size": int(cfg.batch_size),
            "max_epochs": int(cfg.max_epochs),
            "early_stopping_patience": int(cfg.patience),
            "early_stopping_monitor": "val_loss",
            "learning_rate_candidates": [float(lr) for lr in cfg.learning_rates],
            "loss": "binary_crossentropy",
            "optimizer": "Adam",
            "expected_parameter_count": EXPECTED_PARAMETER_COUNT,
            "architecture": "Input(features[2048], float32) -> Dense(1, sigmoid, use_bias=True, name=logit)",
            "shuffle": True,
            "test_used_for_training_or_threshold": False,
        },
        "candidates": candidates,
        "selected_candidate": {
            "learning_rate": selected_lr,
            "best_epoch": selected_summary["best_epoch"],
            "best_val_loss": selected_summary["best_val_loss"],
            "selection_rule": "lowest best validation loss (tie-break: lower learning rate)",
        },
        "threshold_selection": threshold_result,
        "validation": {
            "at_0_5": val_metrics_at_0_5,
            "at_chosen_threshold": val_metrics_at_threshold,
        },
        "test": {
            "evaluated_once_after_freeze": True,
            "threshold_frozen": chosen_threshold,
            "overall": test_metrics,
            "by_category": test_by_category,
            "by_source": test_by_source,
            "category_note": (
                "Only categories present in the processed dataset are reported; no "
                "internship/course/certification subcategories exist in the source data."
            ),
        },
        "bundle_export": {
            "path": BUNDLE_FILENAME,
            "format": bundle["format"],
            "format_version": bundle["format_version"],
            "model_type": bundle["model_type"],
            "feature_spec_version": bundle["feature_spec_version"],
            "feature_dim": bundle["feature_dim"],
            "dtype": bundle["dtype"],
            "threshold": bundle["threshold"],
            "kernel_length": len(bundle["weights"]["kernel"]),
            "bias": bundle["weights"]["bias"],
            "metadata": bundle["metadata"],
            "field_order": list(bundle.keys()),
            "weights_field_order": list(bundle["weights"].keys()),
            "separate_model_version_field": False,
            "sha256": None,  # filled after writing the bundle file
        },
        "reload_verification": reload_verification,
        "sanity_predictions": {"note": SYNTHETIC_SANITY_NOTE, "examples": sanity},
        "limitations": limitations,
    }

    # 8. Write all outputs only now that every computation has succeeded.
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = output_dir / BUNDLE_FILENAME
    save_bundle(bundle, bundle_path)
    bundle_sha = sha256_file(bundle_path)
    report["bundle_export"]["sha256"] = bundle_sha

    # Re-load from disk and verify the exported JSON itself (not just the dict).
    disk_bundle = load_bundle(bundle_path)
    if disk_bundle != bundle:
        raise TrainingError("Exported bundle changed after JSON serialisation round-trip")
    reloaded_model, reloaded_threshold = load_bundle_for_inference(disk_bundle)
    disk_prob = predict_probabilities(reloaded_model, X["test"])
    disk_diff = float(np.abs(test_prob - disk_prob).max()) if test_prob.size else 0.0
    disk_labels_match = bool(
        np.array_equal((test_prob >= chosen_threshold), (disk_prob >= reloaded_threshold))
    )
    report["reload_verification"]["max_abs_probability_diff_disk_bundle_vs_original"] = disk_diff
    report["reload_verification"]["disk_bundle_classification_matches_original"] = disk_labels_match
    if disk_diff > RELOAD_TOLERANCE or not disk_labels_match:
        raise TrainingError("Bundle file round-trip inference verification failed")

    threshold_csv = output_dir / THRESHOLD_CSV_FILENAME
    _write_threshold_csv(threshold_csv, threshold_result["table"])

    predictions_csv = output_dir / TEST_PREDICTIONS_FILENAME
    _write_test_predictions(
        predictions_csv,
        record_ids=test_frame["record_id"].tolist(),
        categories=test_frame["category"].tolist(),
        sources=test_frame["source"].tolist(),
        y_true=y["test"],
        probabilities=test_prob,
        threshold=chosen_threshold,
    )

    report_json = output_dir / REPORT_JSON_FILENAME
    report_md = output_dir / REPORT_MD_FILENAME
    sanity_path = output_dir / SANITY_FILENAME
    _write_json(report_json, report)
    report_md.write_text(render_markdown_report(_json_safe(report)), encoding="utf-8", newline="\n")
    _write_json(sanity_path, {"note": SYNTHETIC_SANITY_NOTE, "examples": sanity})

    files = {
        "bundle": bundle_path,
        "report_json": report_json,
        "report_md": report_md,
        "threshold_csv": threshold_csv,
        "predictions_csv": predictions_csv,
        "sanity_predictions": sanity_path,
    }
    return TrainingResult(report=_json_safe(report), bundle=disk_bundle, files=files)
