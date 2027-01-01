"""Reusable Round 0 vs Round 1 evaluation and comparison pipeline.

Evaluates two canonical ``hoaxprotekt.linear-model`` bundles side-by-side on the
verified Phase 1 processed dataset splits (default ``test`` only) without
modifying either bundle, retraining any model, or tuning thresholds on test
data.  Outputs contain counts, metrics, parameter deltas, prediction-flip
statistics and synthetic sanity checks, and never include raw message text.
"""
from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .approval import DEFAULT_APPROVAL_PATH, approval_status, sha256_file
from .bundle import (
    classify_probability,
    load_bundle,
    predict_probability_matrix,
    validate_bundle,
)
from .datasets import load_processed_splits, verify_processed_dataset
from .errors import BundleValidationError, DataValidationError
from .features import FEATURE_DIM, FEATURE_SPEC_VERSION, extract_feature_matrix
from .metrics import binary_metrics, metrics_by_group
from .sanity_examples import SYNTHETIC_SANITY_NOTE, run_sanity_predictions
from .schema import SPLIT_NAMES

REPORT_SCHEMA = "hoaxprotekt.round-comparison-v1"
DEFAULT_ROUND0_BUNDLE = Path("artifacts/phase2/model_bundle.json")
DEFAULT_DATASET_DIR = Path("dataset/processed/merged")
DEFAULT_OUTPUT_DIR = Path("artifacts/round_comparison")
DEFAULT_SPLITS: tuple[str, ...] = ("test",)

REPORT_JSON_FILENAME = "comparison_report.json"
REPORT_MD_FILENAME = "comparison_report.md"


@dataclass
class ComparisonResult:
    """Container for an in-memory and optionally persisted comparison run."""

    report: dict[str, Any]
    files: dict[str, Path] = field(default_factory=dict)


def _resolve_bundle(
    source: str | Path | Mapping[str, Any],
    *,
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load/validate a bundle from path or mapping and collect metadata."""
    if isinstance(source, Mapping):
        bundle = validate_bundle(source)
        meta = {
            "path": None,
            "sha256": None,
            "round": int(bundle["metadata"]["round"]),
            "created_by": str(bundle["metadata"]["created_by"]),
            "notes": str(bundle["metadata"].get("notes", "")),
            "threshold": float(bundle["threshold"]),
            "format": bundle["format"],
            "format_version": int(bundle["format_version"]),
            "model_type": bundle["model_type"],
            "feature_spec_version": bundle["feature_spec_version"],
            "feature_dim": int(bundle["feature_dim"]),
            "dtype": bundle["dtype"],
        }
        return bundle, meta
    if isinstance(source, (str, Path)):
        path = Path(source)
        bundle = load_bundle(path)
        meta = {
            "path": str(path),
            "sha256": sha256_file(path),
            "round": int(bundle["metadata"]["round"]),
            "created_by": str(bundle["metadata"]["created_by"]),
            "notes": str(bundle["metadata"].get("notes", "")),
            "threshold": float(bundle["threshold"]),
            "format": bundle["format"],
            "format_version": int(bundle["format_version"]),
            "model_type": bundle["model_type"],
            "feature_spec_version": bundle["feature_spec_version"],
            "feature_dim": int(bundle["feature_dim"]),
            "dtype": bundle["dtype"],
        }
        return bundle, meta
    raise BundleValidationError(f"{label} must be a bundle path or mapping")


def _assert_bundles_compatible(
    round0_bundle: Mapping[str, Any],
    round1_bundle: Mapping[str, Any],
) -> None:
    """Verify both bundles share the same format and feature contract."""
    for key in ("format", "format_version", "model_type", "feature_spec_version", "feature_dim", "dtype"):
        if round0_bundle[key] != round1_bundle[key]:
            raise BundleValidationError(
                f"Bundles are incompatible on {key!r}: "
                f"{round0_bundle[key]!r} vs {round1_bundle[key]!r}"
            )


def compute_parameter_delta(
    round0_bundle: Mapping[str, Any],
    round1_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute float64 parameter movement between Round 0 and Round 1 bundles."""
    k0 = np.asarray(round0_bundle["weights"]["kernel"], dtype=np.float64).reshape(-1)
    k1 = np.asarray(round1_bundle["weights"]["kernel"], dtype=np.float64).reshape(-1)
    b0 = float(np.float64(round0_bundle["weights"]["bias"]))
    b1 = float(np.float64(round1_bundle["weights"]["bias"]))

    delta_k = k1 - k0
    norm0 = float(np.linalg.norm(k0))
    norm1 = float(np.linalg.norm(k1))
    cosine_sim = (
        float(np.dot(k0, k1) / (norm0 * norm1)) if norm0 > 0.0 and norm1 > 0.0 else None
    )

    return {
        "kernel_l2_norm": float(np.linalg.norm(delta_k)),
        "kernel_max_abs_change": float(np.max(np.abs(delta_k))),
        "kernel_mean_abs_change": float(np.mean(np.abs(delta_k))),
        "kernel_cosine_similarity": cosine_sim,
        "round0_kernel_range": {
            "min": float(np.min(k0)),
            "max": float(np.max(k0)),
            "max_abs": float(np.max(np.abs(k0))),
            "l2_norm": norm0,
        },
        "round1_kernel_range": {
            "min": float(np.min(k1)),
            "max": float(np.max(k1)),
            "max_abs": float(np.max(np.abs(k1))),
            "l2_norm": norm1,
        },
        "round0_bias": b0,
        "round1_bias": b1,
        "bias_signed_change": float(b1 - b0),
        "bias_abs_change": float(abs(b1 - b0)),
    }


def compute_metric_delta(
    round0_metrics: Mapping[str, Any],
    round1_metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute Round 1 minus Round 0 differences for binary metrics."""
    float_keys = (
        "actual_positive_rate",
        "predicted_positive_rate",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "false_positive_rate",
        "false_negative_rate",
        "true_positive_rate",
        "true_negative_rate",
    )
    deltas: dict[str, Any] = {}
    for key in float_keys:
        v0 = round0_metrics.get(key)
        v1 = round1_metrics.get(key)
        if v0 is None or v1 is None:
            deltas[key] = None
        else:
            deltas[key] = round(float(v1) - float(v0), 6)

    cm0 = round0_metrics["confusion_matrix"]
    cm1 = round1_metrics["confusion_matrix"]
    deltas["confusion_matrix"] = {
        key: int(cm1[key]) - int(cm0[key]) for key in ("tn", "fp", "fn", "tp")
    }
    return deltas


def compute_prediction_flips(
    y_true: Sequence[int] | np.ndarray,
    round0_probs: Sequence[float] | np.ndarray,
    round0_threshold: float,
    round1_probs: Sequence[float] | np.ndarray,
    round1_threshold: float,
) -> dict[str, Any]:
    """Measure probability shifts and classification flips between two rounds."""
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    p0 = np.asarray(round0_probs, dtype=np.float64).reshape(-1)
    p1 = np.asarray(round1_probs, dtype=np.float64).reshape(-1)
    if not (y.shape[0] == p0.shape[0] == p1.shape[0]):
        raise ValueError("y_true, round0_probs and round1_probs must have the same length")

    l0 = (p0 >= float(round0_threshold)).astype(np.int64)
    l1 = (p1 >= float(round1_threshold)).astype(np.int64)
    diff = p1 - p0
    rows = int(y.shape[0])

    unchanged = int((l0 == l1).sum())
    changed = int((l0 != l1).sum())
    flipped_0_to_1 = int(((l0 == 0) & (l1 == 1)).sum())
    flipped_1_to_0 = int(((l0 == 1) & (l1 == 0)).sum())

    tp_gained = int(((y == 1) & (l0 == 0) & (l1 == 1)).sum())
    tp_lost = int(((y == 1) & (l0 == 1) & (l1 == 0)).sum())
    fp_added = int(((y == 0) & (l0 == 0) & (l1 == 1)).sum())
    fp_resolved = int(((y == 0) & (l0 == 1) & (l1 == 0)).sum())

    return {
        "rows": rows,
        "mean_abs_probability_diff": float(np.mean(np.abs(diff))) if rows else 0.0,
        "max_abs_probability_diff": float(np.max(np.abs(diff))) if rows else 0.0,
        "mean_signed_probability_shift": float(np.mean(diff)) if rows else 0.0,
        "round0_predicted_positives": int(l0.sum()),
        "round1_predicted_positives": int(l1.sum()),
        "unchanged_predictions": unchanged,
        "changed_predictions": changed,
        "label_agreement_rate": round(unchanged / rows, 6) if rows else 1.0,
        "flipped_0_to_1": flipped_0_to_1,
        "flipped_1_to_0": flipped_1_to_0,
        "true_positives_gained_fn_to_tp": tp_gained,
        "true_positives_lost_tp_to_fn": tp_lost,
        "false_positives_added_tn_to_fp": fp_added,
        "false_positives_resolved_fp_to_tn": fp_resolved,
        "net_tp_change": tp_gained - tp_lost,
        "net_fp_change": fp_added - fp_resolved,
    }


def _evaluate_split(
    split_name: str,
    *,
    y_true: np.ndarray,
    categories: Sequence[str],
    sources: Sequence[str],
    p0: np.ndarray,
    p1: np.ndarray,
    t0: float,
    t1: float,
) -> dict[str, Any]:
    """Evaluate Round 0 vs Round 1 on one dataset split."""
    r0_overall = binary_metrics(y_true, p0, t0)
    r0_by_cat = metrics_by_group(y_true, p0, categories, t0)
    r0_by_src = metrics_by_group(y_true, p0, sources, t0)

    r1_overall = binary_metrics(y_true, p1, t1)
    r1_by_cat = metrics_by_group(y_true, p1, categories, t1)
    r1_by_src = metrics_by_group(y_true, p1, sources, t1)

    cat_deltas = {
        group: compute_metric_delta(r0_by_cat[group], r1_by_cat[group])
        for group in sorted(r0_by_cat)
    }
    src_deltas = {
        group: compute_metric_delta(r0_by_src[group], r1_by_src[group])
        for group in sorted(r0_by_src)
    }

    flips = compute_prediction_flips(y_true, p0, t0, p1, t1)
    thresholds_match = math.isclose(t0, t1, rel_tol=0.0, abs_tol=1e-12)

    result: dict[str, Any] = {
        "split": split_name,
        "rows": int(y_true.shape[0]),
        "thresholds_match": thresholds_match,
        "round0": {
            "threshold": float(t0),
            "overall": r0_overall,
            "by_category": r0_by_cat,
            "by_source": r0_by_src,
        },
        "round1": {
            "threshold": float(t1),
            "overall": r1_overall,
            "by_category": r1_by_cat,
            "by_source": r1_by_src,
        },
        "metric_delta": {
            "overall": compute_metric_delta(r0_overall, r1_overall),
            "by_category": cat_deltas,
            "by_source": src_deltas,
        },
        "prediction_flips": flips,
    }

    if not thresholds_match:
        r1_at_t0_overall = binary_metrics(y_true, p1, t0)
        r1_at_t0_by_cat = metrics_by_group(y_true, p1, categories, t0)
        r1_at_t0_by_src = metrics_by_group(y_true, p1, sources, t0)
        result["round1_at_round0_threshold"] = {
            "threshold": float(t0),
            "overall": r1_at_t0_overall,
            "by_category": r1_at_t0_by_cat,
            "by_source": r1_at_t0_by_src,
            "metric_delta": {
                "overall": compute_metric_delta(r0_overall, r1_at_t0_overall),
                "by_category": {
                    group: compute_metric_delta(r0_by_cat[group], r1_at_t0_by_cat[group])
                    for group in sorted(r0_by_cat)
                },
                "by_source": {
                    group: compute_metric_delta(r0_by_src[group], r1_at_t0_by_src[group])
                    for group in sorted(r0_by_src)
                },
            },
            "prediction_flips": compute_prediction_flips(y_true, p0, t0, p1, t0),
        }

    return result


def _compare_sanity_examples(
    round0_bundle: Mapping[str, Any],
    round1_bundle: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare Round 0 and Round 1 on the hand-written synthetic sanity suite."""
    s0 = run_sanity_predictions(round0_bundle)
    s1 = run_sanity_predictions(round1_bundle)
    items: list[dict[str, Any]] = []
    for a, b in zip(s0, s1):
        items.append(
            {
                "name": a["name"],
                "category": a["category"],
                "round0_probability": a["probability"],
                "round0_label": a["label"],
                "round1_probability": b["probability"],
                "round1_label": b["label"],
                "probability_delta": float(b["probability"] - a["probability"]),
                "label_changed": a["label"] != b["label"],
            }
        )
    return {
        "note": SYNTHETIC_SANITY_NOTE,
        "round0_threshold": float(round0_bundle["threshold"]),
        "round1_threshold": float(round1_bundle["threshold"]),
        "examples": items,
    }


def _write_comparison_csv(
    path: Path,
    *,
    record_ids: Sequence[str],
    categories: Sequence[str],
    sources: Sequence[str],
    y_true: np.ndarray,
    p0: np.ndarray,
    t0: float,
    p1: np.ndarray,
    t1: float,
) -> None:
    """Write per-row prediction comparison CSV (never includes message text)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "record_id",
                "true_label",
                "round0_probability",
                "round0_label",
                "round1_probability",
                "round1_label",
                "probability_delta",
                "prediction_changed",
                "category",
                "source",
            ]
        )
        for rid, cat, src, truth, prob0, prob1 in zip(
            record_ids, categories, sources, y_true, p0, p1
        ):
            lbl0 = classify_probability(float(prob0), t0)
            lbl1 = classify_probability(float(prob1), t1)
            writer.writerow(
                [
                    rid,
                    int(truth),
                    f"{float(prob0):.10f}",
                    lbl0,
                    f"{float(prob1):.10f}",
                    lbl1,
                    f"{float(prob1 - prob0):.10f}",
                    int(lbl0 != lbl1),
                    cat,
                    src,
                ]
            )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _fmt_delta(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:+.{digits}f}" if isinstance(value, float) else f"{value:+d}"
    return str(value)


def render_comparison_markdown(report: Mapping[str, Any]) -> str:
    """Render a human-readable Markdown Round 0 vs Round 1 evaluation report."""
    r0 = report["bundles"]["round0"]
    r1 = report["bundles"]["round1"]
    pd_info = report["parameter_delta"]

    lines: list[str] = [
        "# Hoaxprotekt Round 0 vs Round 1 Evaluation Report",
        "",
        f"- **Feature spec:** `{r0['feature_spec_version']}` ({r0['feature_dim']} dims, `{r0['dtype']}`)",
        f"- **Dataset dir:** `{report['dataset']['dataset_dir']}` (`{report['dataset']['total_rows']}` total rows)",
        f"- **Dataset approval status:** `approved={report['dataset_approval']['approved']}`",
        f"- **Evaluated splits:** `{', '.join(report['evaluated_splits'])}`",
        "- **Screening signal only:** model outputs are screening signals, not proof of fraud.",
        "",
        "## Bundle Metadata",
        "",
        "| Property | Round 0 | Round 1 |",
        "| --- | --- | --- |",
        f"| Path | `{r0['path'] or 'in-memory'}` | `{r1['path'] or 'in-memory'}` |",
        f"| SHA-256 | `{r0['sha256'] or 'n/a'}` | `{r1['sha256'] or 'n/a'}` |",
        f"| `metadata.round` | {r0['round']} | {r1['round']} |",
        f"| `metadata.created_by` | `{r0['created_by']}` | `{r1['created_by']}` |",
        f"| Threshold | `{r0['threshold']}` | `{r1['threshold']}` |",
        "",
        "## Parameter Movement (Round 0 → Round 1)",
        "",
        f"- **Kernel L2 norm (`||k1 - k0||_2`):** `{pd_info['kernel_l2_norm']:.6f}`",
        f"- **Kernel max `|Δk|`:** `{pd_info['kernel_max_abs_change']:.6f}`",
        f"- **Kernel mean `|Δk|`:** `{pd_info['kernel_mean_abs_change']:.6f}`",
        f"- **Kernel cosine similarity:** `{_fmt(pd_info['kernel_cosine_similarity'], 6)}`",
        f"- **Round 0 kernel range:** `[{pd_info['round0_kernel_range']['min']:.6f}, {pd_info['round0_kernel_range']['max']:.6f}]`",
        f"- **Round 1 kernel range:** `[{pd_info['round1_kernel_range']['min']:.6f}, {pd_info['round1_kernel_range']['max']:.6f}]`",
        f"- **Bias (`b0` → `b1`, Δ):** `{pd_info['round0_bias']:.6f}` → `{pd_info['round1_bias']:.6f}` (`{_fmt_delta(pd_info['bias_signed_change'], 6)}`)",
    ]

    for split_name in report["evaluated_splits"]:
        sp = report["splits"][split_name]
        o0 = sp["round0"]["overall"]
        o1 = sp["round1"]["overall"]
        od = sp["metric_delta"]["overall"]
        fl = sp["prediction_flips"]
        lines.extend(
            [
                "",
                f"## Split: `{split_name}` ({sp['rows']} rows)",
                "",
                f"- **Thresholds:** Round 0 = `{sp['round0']['threshold']}`, Round 1 = `{sp['round1']['threshold']}` (match: `{sp['thresholds_match']}`)",
                "",
                "### Overall Metrics",
                "",
                "| Metric | Round 0 | Round 1 | Delta (R1 - R0) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "false_positive_rate", "false_negative_rate"):
            lines.append(
                f"| {metric} | {_fmt(o0[metric])} | {_fmt(o1[metric])} | {_fmt_delta(od[metric])} |"
            )
        cm0 = o0["confusion_matrix"]
        cm1 = o1["confusion_matrix"]
        cmd = od["confusion_matrix"]
        lines.extend(
            [
                f"| confusion (TN/FP/FN/TP) | {cm0['tn']}/{cm0['fp']}/{cm0['fn']}/{cm0['tp']} | {cm1['tn']}/{cm1['fp']}/{cm1['fn']}/{cm1['tp']} | {cmd['tn']:+d}/{cmd['fp']:+d}/{cmd['fn']:+d}/{cmd['tp']:+d} |",
                "",
                "### Prediction Stability & Flips",
                "",
                f"- **Label agreement rate:** `{fl['label_agreement_rate']:.6f}` ({fl['unchanged_predictions']}/{fl['rows']} unchanged, {fl['changed_predictions']} changed)",
                f"- **Mean / Max `|Δp|`:** `{fl['mean_abs_probability_diff']:.6f}` / `{fl['max_abs_probability_diff']:.6f}` (mean signed shift `{fl['mean_signed_probability_shift']:+.6f}`)",
                f"- **Flips `0 -> 1` / `1 -> 0`:** `{fl['flipped_0_to_1']}` / `{fl['flipped_1_to_0']}`",
                f"- **True positives gained (`FN -> TP`) / lost (`TP -> FN`):** `{fl['true_positives_gained_fn_to_tp']}` / `{fl['true_positives_lost_tp_to_fn']}` (net `{fl['net_tp_change']:+d}`)",
                f"- **False positives added (`TN -> FP`) / resolved (`FP -> TN`):** `{fl['false_positives_added_tn_to_fp']}` / `{fl['false_positives_resolved_fp_to_tn']}` (net `{fl['net_fp_change']:+d}`)",
                "",
                "### By Category",
                "",
                "| Category | Rows | R0 Prec / Rec / F1 | R1 Prec / Rec / F1 | ΔF1 | R0 FPR → R1 FPR (Δ) |",
                "| --- | ---: | --- | --- | ---: | --- |",
            ]
        )
        for cat in sorted(sp["round0"]["by_category"]):
            c0 = sp["round0"]["by_category"][cat]
            c1 = sp["round1"]["by_category"][cat]
            cd = sp["metric_delta"]["by_category"][cat]
            lines.append(
                f"| {cat} | {c0['rows']} | {_fmt(c0['precision'])} / {_fmt(c0['recall'])} / {_fmt(c0['f1'])} | "
                f"{_fmt(c1['precision'])} / {_fmt(c1['recall'])} / {_fmt(c1['f1'])} | {_fmt_delta(cd['f1'])} | "
                f"{_fmt(c0['false_positive_rate'])} → {_fmt(c1['false_positive_rate'])} ({_fmt_delta(cd['false_positive_rate'])}) |"
            )

        lines.extend(
            [
                "",
                "### By Source",
                "",
                "| Source | Rows | R0 Prec / Rec / F1 / AUC | R1 Prec / Rec / F1 / AUC | ΔF1 | R0 FPR → R1 FPR (Δ) |",
                "| --- | ---: | --- | --- | ---: | --- |",
            ]
        )
        for src in sorted(sp["round0"]["by_source"]):
            s0 = sp["round0"]["by_source"][src]
            s1 = sp["round1"]["by_source"][src]
            sd = sp["metric_delta"]["by_source"][src]
            lines.append(
                f"| {src} | {s0['rows']} | {_fmt(s0['precision'])} / {_fmt(s0['recall'])} / {_fmt(s0['f1'])} / {_fmt(s0['roc_auc'])} | "
                f"{_fmt(s1['precision'])} / {_fmt(s1['recall'])} / {_fmt(s1['f1'])} / {_fmt(s1['roc_auc'])} | {_fmt_delta(sd['f1'])} | "
                f"{_fmt(s0['false_positive_rate'])} → {_fmt(s1['false_positive_rate'])} ({_fmt_delta(sd['false_positive_rate'])}) |"
            )

    sanity = report["sanity_comparison"]
    lines.extend(
        [
            "",
            "## Synthetic Sanity Comparison",
            "",
            f"**{sanity['note']}**",
            "",
            "| Example | R0 Prob (Label) | R1 Prob (Label) | ΔProb | Changed? |",
            "| --- | --- | --- | ---: | --- |",
        ]
    )
    for item in sanity["examples"]:
        lines.append(
            f"| {item['name']} | {item['round0_probability']:.6f} ({item['round0_label']}) | "
            f"{item['round1_probability']:.6f} ({item['round1_label']}) | "
            f"{item['probability_delta']:+.6f} | {item['label_changed']} |"
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_round_comparison(
    *,
    round0_bundle: str | Path | Mapping[str, Any] = DEFAULT_ROUND0_BUNDLE,
    round1_bundle: str | Path | Mapping[str, Any],
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    splits: Sequence[str] = DEFAULT_SPLITS,
    output_dir: str | Path | None = DEFAULT_OUTPUT_DIR,
    approval_path: str | Path = DEFAULT_APPROVAL_PATH,
    write_predictions_csv: bool = True,
) -> ComparisonResult:
    """Evaluate Round 0 and Round 1 bundles on the same processed dataset splits."""
    selected_splits = tuple(splits)
    if not selected_splits:
        raise DataValidationError("At least one split must be selected for evaluation")
    for split_name in selected_splits:
        if split_name not in SPLIT_NAMES:
            raise DataValidationError(
                f"Unsupported split {split_name!r}; expected one of {SPLIT_NAMES}"
            )
    if len(set(selected_splits)) != len(selected_splits):
        raise DataValidationError("Duplicate split names provided")

    r0_bundle, r0_meta = _resolve_bundle(round0_bundle, label="round0_bundle")
    r1_bundle, r1_meta = _resolve_bundle(round1_bundle, label="round1_bundle")
    _assert_bundles_compatible(r0_bundle, r1_bundle)

    ds_dir = Path(dataset_dir)
    dataset_summary = verify_processed_dataset(ds_dir)
    frames = load_processed_splits(ds_dir)
    approval = approval_status(ds_dir, approval_path)

    parameter_delta = compute_parameter_delta(r0_bundle, r1_bundle)
    t0 = float(r0_bundle["threshold"])
    t1 = float(r1_bundle["threshold"])

    split_reports: dict[str, Any] = {}
    split_prediction_payloads: dict[str, dict[str, Any]] = {}

    for split_name in selected_splits:
        frame = frames[split_name]
        X_split = extract_feature_matrix(frame["message"].tolist())
        y_split = frame["label"].astype(str).astype(np.int64).to_numpy()
        if X_split.shape != (len(frame), FEATURE_DIM) or X_split.dtype != np.float32:
            raise DataValidationError(
                f"Unexpected feature matrix for {split_name}: {X_split.shape} {X_split.dtype}"
            )
        p0 = predict_probability_matrix(X_split, r0_bundle)
        p1 = predict_probability_matrix(X_split, r1_bundle)
        categories = frame["category"].astype(str).tolist()
        sources = frame["source"].astype(str).tolist()

        split_reports[split_name] = _evaluate_split(
            split_name,
            y_true=y_split,
            categories=categories,
            sources=sources,
            p0=p0,
            p1=p1,
            t0=t0,
            t1=t1,
        )
        split_prediction_payloads[split_name] = {
            "record_ids": frame["record_id"].astype(str).tolist(),
            "categories": categories,
            "sources": sources,
            "y_true": y_split,
            "p0": p0,
            "p1": p1,
        }

    sanity_comparison = _compare_sanity_examples(r0_bundle, r1_bundle)

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "feature_dim": FEATURE_DIM,
        "bundles": {
            "round0": r0_meta,
            "round1": r1_meta,
            "round_delta": int(r1_meta["round"] - r0_meta["round"]),
        },
        "dataset": {
            "dataset_dir": str(ds_dir),
            "quality_report_sha256": dataset_summary["quality_report_sha256"],
            "total_rows": dataset_summary["total_rows"],
            "duplicate_leakage": dataset_summary["duplicate_leakage"],
        },
        "dataset_approval": approval,
        "evaluated_splits": list(selected_splits),
        "parameter_delta": parameter_delta,
        "splits": split_reports,
        "sanity_comparison": sanity_comparison,
        "notes": [
            "Labels are source-provided and were not validated by the AI engine.",
            "Model outputs are screening signals only, not proof that an offer is fraudulent.",
            "No dataset rows were modified and no threshold tuning was performed on test data.",
        ],
    }

    written_files: dict[str, Path] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / REPORT_JSON_FILENAME
        md_path = out / REPORT_MD_FILENAME
        _write_json(json_path, report)
        md_path.write_text(
            render_comparison_markdown(report), encoding="utf-8", newline="\n"
        )
        written_files["report_json"] = json_path
        written_files["report_md"] = md_path

        if write_predictions_csv:
            for split_name, payload in split_prediction_payloads.items():
                csv_path = out / f"{split_name}_comparison_predictions.csv"
                _write_comparison_csv(
                    csv_path,
                    record_ids=payload["record_ids"],
                    categories=payload["categories"],
                    sources=payload["sources"],
                    y_true=payload["y_true"],
                    p0=payload["p0"],
                    t0=t0,
                    p1=payload["p1"],
                    t1=t1,
                )
                written_files[f"{split_name}_predictions_csv"] = csv_path

    return ComparisonResult(report=report, files=written_files)
