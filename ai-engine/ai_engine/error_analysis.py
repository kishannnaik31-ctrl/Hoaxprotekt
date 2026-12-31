"""Phase 4 baseline error-analysis pipeline for the Round 0 model.

Evaluates an unchanged canonical ``hoaxprotekt.linear-model`` bundle on an
approved Phase 1 split (default: ``test``) and produces structured JSON and
Markdown error analyses covering:

* confusion-matrix outcome counts and percentages (TP, FP, FN, TN);
* error rates and shares by ``category``, ``source``, and ``(category, source)``;
* probability distribution statistics for correct vs incorrect predictions;
* probability-bin and threshold-relative band concentration of FP and FN errors;
* non-sensitive structural length/token-count statistics by outcome.

Never modifies the model bundle, retrains weights, tunes thresholds, or emits
raw message text or personal information.
"""
from __future__ import annotations

import csv
import json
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
from .features import FEATURE_DIM, FEATURE_SPEC_VERSION, extract_feature_matrix, tokenize
from .metrics import binary_metrics, metrics_by_group
from .schema import SPLIT_NAMES

REPORT_SCHEMA = "hoaxprotekt.baseline-error-analysis-v1"
DEFAULT_ROUND0_BUNDLE = Path("artifacts/phase2/model_bundle.json")
DEFAULT_DATASET_DIR = Path("dataset/processed/merged")
DEFAULT_OUTPUT_DIR = Path("artifacts/phase4/baseline_error_analysis")
DEFAULT_SPLIT = "test"

REPORT_JSON_FILENAME = "error_analysis.json"
REPORT_MD_FILENAME = "error_analysis.md"
RECORDS_CSV_FILENAME = "error_records.csv"

OUTCOME_ORDER = ("tp", "fp", "fn", "tn")


@dataclass
class ErrorAnalysisResult:
    """Container for baseline error-analysis outputs."""

    report: dict[str, Any]
    files: dict[str, Path] = field(default_factory=dict)


def _pct(numerator: int, denominator: int) -> float:
    return round((100.0 * numerator) / denominator, 4) if denominator else 0.0


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 6) if denominator else 0.0


def summarize_distribution(values: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Compute float64 descriptive statistics without raising on empty slices."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    count = int(arr.size)
    if count == 0:
        return {
            "count": 0,
            "min": None,
            "p05": None,
            "p25": None,
            "median": None,
            "mean": None,
            "std": None,
            "p75": None,
            "p95": None,
            "max": None,
        }
    return {
        "count": count,
        "min": float(np.min(arr)),
        "p05": float(np.percentile(arr, 5)),
        "p25": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "p75": float(np.percentile(arr, 75)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
    }


def _classify_outcomes(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return predicted binary labels and string outcome array ('tp'/'fp'/'fn'/'tn')."""
    preds = (probs >= float(threshold)).astype(np.int64)
    outcomes = np.empty(y_true.shape[0], dtype=object)
    outcomes[(y_true == 1) & (preds == 1)] = "tp"
    outcomes[(y_true == 0) & (preds == 1)] = "fp"
    outcomes[(y_true == 1) & (preds == 0)] = "fn"
    outcomes[(y_true == 0) & (preds == 0)] = "tn"
    return preds, outcomes


def _outcome_counts_and_percentages(
    y_true: np.ndarray,
    preds: np.ndarray,
) -> dict[str, Any]:
    """Compute TP/FP/FN/TN counts and percentages of total, class, and error pool."""
    total = int(y_true.shape[0])
    tp = int(((y_true == 1) & (preds == 1)).sum())
    fp = int(((y_true == 0) & (preds == 1)).sum())
    fn = int(((y_true == 1) & (preds == 0)).sum())
    tn = int(((y_true == 0) & (preds == 0)).sum())
    total_errors = fp + fn
    total_correct = tp + tn
    actual_positives = tp + fn
    actual_negatives = tn + fp
    predicted_positives = tp + fp
    predicted_negatives = tn + fn

    return {
        "total_rows": total,
        "actual_positives": actual_positives,
        "actual_negatives": actual_negatives,
        "predicted_positives": predicted_positives,
        "predicted_negatives": predicted_negatives,
        "total_correct": total_correct,
        "total_errors": total_errors,
        "correct_pct_of_total": _pct(total_correct, total),
        "error_pct_of_total": _pct(total_errors, total),
        "outcomes": {
            "tp": {
                "count": tp,
                "pct_of_total": _pct(tp, total),
                "pct_of_actual_positives": _pct(tp, actual_positives),
                "pct_of_predicted_positives": _pct(tp, predicted_positives),
            },
            "fp": {
                "count": fp,
                "pct_of_total": _pct(fp, total),
                "pct_of_actual_negatives": _pct(fp, actual_negatives),
                "pct_of_predicted_positives": _pct(fp, predicted_positives),
                "pct_of_all_errors": _pct(fp, total_errors),
            },
            "fn": {
                "count": fn,
                "pct_of_total": _pct(fn, total),
                "pct_of_actual_positives": _pct(fn, actual_positives),
                "pct_of_predicted_negatives": _pct(fn, predicted_negatives),
                "pct_of_all_errors": _pct(fn, total_errors),
            },
            "tn": {
                "count": tn,
                "pct_of_total": _pct(tn, total),
                "pct_of_actual_negatives": _pct(tn, actual_negatives),
                "pct_of_predicted_negatives": _pct(tn, predicted_negatives),
            },
        },
    }


def _group_error_breakdown(
    y_true: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    groups: Sequence[str],
    threshold: float,
    *,
    total_errors_overall: int,
    total_fp_overall: int,
    total_fn_overall: int,
) -> dict[str, Any]:
    """Compute metrics and error shares for every distinct group label."""
    group_metrics = metrics_by_group(y_true, probs, groups, threshold)
    group_arr = np.asarray([str(g) for g in groups], dtype=object)
    breakdown: dict[str, Any] = {}
    for group in sorted(group_metrics):
        mask = group_arr == group
        yt = y_true[mask]
        pr = preds[mask]
        rows = int(yt.shape[0])
        positives = int((yt == 1).sum())
        negatives = int((yt == 0).sum())
        tp = int(((yt == 1) & (pr == 1)).sum())
        fp = int(((yt == 0) & (pr == 1)).sum())
        fn = int(((yt == 1) & (pr == 0)).sum())
        tn = int(((yt == 0) & (pr == 0)).sum())
        errors = fp + fn
        breakdown[group] = {
            **group_metrics[group],
            "actual_positives": positives,
            "actual_negatives": negatives,
            "errors": errors,
            "error_rate": _rate(errors, rows),
            "error_pct_of_group": _pct(errors, rows),
            "fp_pct_of_group_negatives": _pct(fp, negatives),
            "fn_pct_of_group_positives": _pct(fn, positives),
            "share_of_all_errors_pct": _pct(errors, total_errors_overall),
            "share_of_all_fp_pct": _pct(fp, total_fp_overall),
            "share_of_all_fn_pct": _pct(fn, total_fn_overall),
            "probability_distribution_fp": summarize_distribution(
                probs[mask & (y_true == 0) & (preds == 1)]
            ),
            "probability_distribution_fn": summarize_distribution(
                probs[mask & (y_true == 1) & (preds == 0)]
            ),
        }
    return breakdown


def _build_probability_bins(
    y_true: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    edges: Sequence[tuple[str, float, float, bool]],
    *,
    total_rows: int,
    total_errors: int,
    total_fp: int,
    total_fn: int,
) -> list[dict[str, Any]]:
    """Bin predictions and errors into [low, high) or [low, high] intervals."""
    rows_out: list[dict[str, Any]] = []
    for label, low, high, include_high in edges:
        if include_high:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs >= low) & (probs < high)
        yt = y_true[mask]
        pr = preds[mask]
        n = int(yt.shape[0])
        tp = int(((yt == 1) & (pr == 1)).sum())
        fp = int(((yt == 0) & (pr == 1)).sum())
        fn = int(((yt == 1) & (pr == 0)).sum())
        tn = int(((yt == 0) & (pr == 0)).sum())
        errors = fp + fn
        rows_out.append(
            {
                "range": label,
                "lower": float(low),
                "upper": float(high),
                "upper_inclusive": bool(include_high),
                "total_rows": n,
                "pct_of_total_rows": _pct(n, total_rows),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "errors": errors,
                "error_rate_in_range": _rate(errors, n),
                "share_of_all_errors_pct": _pct(errors, total_errors),
                "share_of_all_fp_pct": _pct(fp, total_fp),
                "share_of_all_fn_pct": _pct(fn, total_fn),
            }
        )
    return rows_out


def _operational_bands(threshold: float) -> list[tuple[str, float, float, bool]]:
    """Construct non-overlapping operational probability bands around threshold."""
    t = round(float(threshold), 6)
    if t < 0.5:
        pts = sorted({0.0, min(0.10, t), t, 0.50, 0.80, 1.0})
    else:
        pts = sorted({0.0, 0.10, 0.50, t, max(0.80, t), 1.0})
    bands: list[tuple[str, float, float, bool]] = []
    for idx in range(len(pts) - 1):
        low = pts[idx]
        high = pts[idx + 1]
        inc = idx == len(pts) - 2
        right_bracket = "]" if inc else ")"
        bands.append((f"[{low:.2f}, {high:.2f}{right_bracket}", low, high, inc))
    return bands


def _decile_bins() -> list[tuple[str, float, float, bool]]:
    """Fixed 0.10-width probability bins across [0.0, 1.0]."""
    bins: list[tuple[str, float, float, bool]] = []
    for idx in range(10):
        low = round(idx * 0.1, 2)
        high = round((idx + 1) * 0.1, 2)
        inc = idx == 9
        right_bracket = "]" if inc else ")"
        bins.append((f"[{low:.1f}, {high:.1f}{right_bracket}", low, high, inc))
    return bins


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _write_records_csv(
    path: Path,
    *,
    record_ids: Sequence[str],
    y_true: np.ndarray,
    probs: np.ndarray,
    preds: np.ndarray,
    outcomes: np.ndarray,
    categories: Sequence[str],
    sources: Sequence[str],
    char_lengths: Sequence[int],
    token_counts: Sequence[int],
) -> None:
    """Write per-row outcome metadata without raw message text or PII."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            [
                "record_id",
                "true_label",
                "probability",
                "predicted_label",
                "outcome",
                "category",
                "source",
                "char_length",
                "token_count",
            ]
        )
        for rid, truth, prob, pred, outc, cat, src, clen, tcnt in zip(
            record_ids,
            y_true,
            probs,
            preds,
            outcomes,
            categories,
            sources,
            char_lengths,
            token_counts,
        ):
            writer.writerow(
                [
                    rid,
                    int(truth),
                    f"{float(prob):.10f}",
                    int(pred),
                    str(outc),
                    cat,
                    src,
                    int(clen),
                    int(tcnt),
                ]
            )


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_error_analysis_markdown(report: Mapping[str, Any]) -> str:
    """Render human-readable Phase 4 baseline error-analysis report."""
    b = report["bundle"]
    s = report["summary"]
    om = report["overall_metrics"]
    oc = s["outcomes"]
    conc = report["error_concentration"]

    lines: list[str] = [
        "# Hoaxprotekt Phase 4 — Round 0 Baseline Error Analysis",
        "",
        f"- **Bundle:** `{b['path'] or 'in-memory'}` (`round={b['round']}`, `created_by={b['created_by']}`)",
        f"- **Bundle SHA-256:** `{b['sha256'] or 'n/a'}`",
        f"- **Feature spec / dimension:** `{b['feature_spec_version']}` / `{b['feature_dim']}` (`{b['dtype']}`)",
        f"- **Preserved decision threshold:** `{b['threshold']}` (`p >= {b['threshold']}`)",
        f"- **Dataset / split:** `{report['dataset']['dataset_dir']}` / `{report['split']}` (`{s['total_rows']}` rows)",
        f"- **Dataset approval:** `approved={report['dataset_approval']['approved']}`",
        "- **Privacy:** report contains aggregate counts, distributions, and non-sensitive IDs only; no raw message text.",
        "",
        "## 1. Overall Performance & Outcome Breakdown",
        "",
        f"- **Accuracy:** `{om['accuracy']:.4f}` | **Precision:** `{om['precision']:.4f}` | "
        f"**Recall:** `{om['recall']:.4f}` | **F1:** `{om['f1']:.4f}`",
        f"- **ROC-AUC:** `{_fmt(om['roc_auc'], 6)}` | **PR-AUC:** `{_fmt(om['pr_auc'], 6)}` | "
        f"**FPR:** `{om['false_positive_rate']:.4f}` | **FNR:** `{om['false_negative_rate']:.4f}`",
        f"- **Correct predictions:** `{s['total_correct']}` / `{s['total_rows']}` (`{s['correct_pct_of_total']:.2f}%`) | "
        f"**Total errors:** `{s['total_errors']}` (`{s['error_pct_of_total']:.2f}%`)",
        "",
        "| Outcome | Meaning | Count | % of Split | % of True Class | % of Predicted Class | % of All Errors |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        f"| **TP** | Scam caught | {oc['tp']['count']} | {oc['tp']['pct_of_total']:.2f}% | {oc['tp']['pct_of_actual_positives']:.2f}% (recall) | {oc['tp']['pct_of_predicted_positives']:.2f}% (precision) | n/a |",
        f"| **FP** | Legitimate flagged (false alarm) | {oc['fp']['count']} | {oc['fp']['pct_of_total']:.2f}% | {oc['fp']['pct_of_actual_negatives']:.2f}% (FPR) | {oc['fp']['pct_of_predicted_positives']:.2f}% (FDR) | {oc['fp']['pct_of_all_errors']:.2f}% |",
        f"| **FN** | Scam missed | {oc['fn']['count']} | {oc['fn']['pct_of_total']:.2f}% | {oc['fn']['pct_of_actual_positives']:.2f}% (FNR) | {oc['fn']['pct_of_predicted_negatives']:.2f}% | {oc['fn']['pct_of_all_errors']:.2f}% |",
        f"| **TN** | Legitimate cleared | {oc['tn']['count']} | {oc['tn']['pct_of_total']:.2f}% | {oc['tn']['pct_of_actual_negatives']:.2f}% (TNR) | {oc['tn']['pct_of_predicted_negatives']:.2f}% | n/a |",
        "",
        "## 2. Errors by Category",
        "",
        "| Category | Rows | Pos / Neg | TP / FP / FN / TN | Errors (Err %) | FPR | FNR | Prec / Rec / F1 | Share of FP | Share of FN |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |",
    ]
    for cat, info in report["by_category"].items():
        cm = info["confusion_matrix"]
        lines.append(
            f"| `{cat}` | {info['rows']} | {info['actual_positives']} / {info['actual_negatives']} | "
            f"{cm['tp']} / {cm['fp']} / {cm['fn']} / {cm['tn']} | "
            f"{info['errors']} ({info['error_pct_of_group']:.2f}%) | "
            f"{info['false_positive_rate']:.4f} | {info['false_negative_rate']:.4f} | "
            f"{info['precision']:.4f} / {info['recall']:.4f} / {info['f1']:.4f} | "
            f"{info['share_of_all_fp_pct']:.2f}% | {info['share_of_all_fn_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 3. Errors by Dataset Source",
            "",
            "| Source | Rows | Pos / Neg | TP / FP / FN / TN | Errors (Err %) | FPR | FNR | Prec / Rec / F1 | Share of FP | Share of FN |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |",
        ]
    )
    for src, info in report["by_source"].items():
        cm = info["confusion_matrix"]
        lines.append(
            f"| `{src}` | {info['rows']} | {info['actual_positives']} / {info['actual_negatives']} | "
            f"{cm['tp']} / {cm['fp']} / {cm['fn']} / {cm['tn']} | "
            f"{info['errors']} ({info['error_pct_of_group']:.2f}%) | "
            f"{info['false_positive_rate']:.4f} | {info['false_negative_rate']:.4f} | "
            f"{info['precision']:.4f} / {info['recall']:.4f} / {info['f1']:.4f} | "
            f"{info['share_of_all_fp_pct']:.2f}% | {info['share_of_all_fn_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Probability Distributions (Correct vs Incorrect & Per Outcome)",
            "",
            "| Subset | Count | Min | P05 | P25 | Median | Mean | Std | P75 | P95 | Max |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, key in (
        ("Correct (TP + TN)", "correct"),
        ("Incorrect (FP + FN)", "incorrect"),
        ("TP (scam caught)", "tp"),
        ("FP (false alarm)", "fp"),
        ("FN (scam missed)", "fn"),
        ("TN (legitimate cleared)", "tn"),
    ):
        d = report["probability_distributions"][key]
        lines.append(
            f"| {label} | {d['count']} | {_fmt(d['min'])} | {_fmt(d['p05'])} | {_fmt(d['p25'])} | "
            f"{_fmt(d['median'])} | {_fmt(d['mean'])} | {_fmt(d['std'])} | "
            f"{_fmt(d['p75'])} | {_fmt(d['p95'])} | {_fmt(d['max'])} |"
        )

    lines.extend(
        [
            "",
            "## 5. Error Concentration by Confidence Range",
            "",
            f"- **Peak overall error decile:** `{conc['peak_error_decile']['range']}` "
            f"({conc['peak_error_decile']['errors']} errors, {conc['peak_error_decile']['share_of_all_errors_pct']:.2f}% of all errors)",
            f"- **Peak FP decile:** `{conc['peak_fp_decile']['range']}` "
            f"({conc['peak_fp_decile']['fp']} FPs, {conc['peak_fp_decile']['share_of_all_fp_pct']:.2f}% of all FPs)",
            f"- **Peak FN decile:** `{conc['peak_fn_decile']['range']}` "
            f"({conc['peak_fn_decile']['fn']} FNs, {conc['peak_fn_decile']['share_of_all_fn_pct']:.2f}% of all FNs)",
            f"- **Threshold-induced FP band (`[{b['threshold']:.2f}, 0.50)`):** "
            f"`{conc['threshold_boundary_fp_count']}` FPs (`{conc['threshold_boundary_fp_pct']:.2f}%` of all FPs)",
            "",
            "### 5.1 Operational Confidence Bands (Threshold-Aligned)",
            "",
            "| Probability Band | Rows (% Split) | TP | FP | FN | TN | Errors | Bin Err Rate | Share of Errors | Share of FP | Share of FN |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["confidence_bands"]["operational_bands"]:
        lines.append(
            f"| `{row['range']}` | {row['total_rows']} ({row['pct_of_total_rows']:.2f}%) | "
            f"{row['tp']} | {row['fp']} | {row['fn']} | {row['tn']} | {row['errors']} | "
            f"{row['error_rate_in_range']:.4f} | {row['share_of_all_errors_pct']:.2f}% | "
            f"{row['share_of_all_fp_pct']:.2f}% | {row['share_of_all_fn_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "### 5.2 Probability Deciles (0.10 Bins)",
            "",
            "| Decile | Rows (% Split) | TP | FP | FN | TN | Errors | Bin Err Rate | Share of Errors | Share of FP | Share of FN |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in report["confidence_bands"]["decile_bins"]:
        lines.append(
            f"| `{row['range']}` | {row['total_rows']} ({row['pct_of_total_rows']:.2f}%) | "
            f"{row['tp']} | {row['fp']} | {row['fn']} | {row['tn']} | {row['errors']} | "
            f"{row['error_rate_in_range']:.4f} | {row['share_of_all_errors_pct']:.2f}% | "
            f"{row['share_of_all_fp_pct']:.2f}% | {row['share_of_all_fn_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 6. Message Structure Stats by Outcome (Non-Sensitive)",
            "",
            "| Outcome | Count | Zero-Token Rows | Char Len (Min / Med / Mean / Max) | Token Count (Min / Med / Mean / Max) |",
            "| --- | ---: | ---: | --- | --- |",
        ]
    )
    for outc in OUTCOME_ORDER:
        st = report["structural_stats_by_outcome"][outc]
        cl = st["char_length"]
        tc = st["token_count"]
        lines.append(
            f"| `{outc.upper()}` | {st['count']} | {st['zero_token_rows']} | "
            f"{_fmt(cl['min'], 0)} / {_fmt(cl['median'], 1)} / {_fmt(cl['mean'], 1)} / {_fmt(cl['max'], 0)} | "
            f"{_fmt(tc['min'], 0)} / {_fmt(tc['median'], 1)} / {_fmt(tc['mean'], 1)} / {_fmt(tc['max'], 0)} |"
        )

    lines.extend(["", "## 7. Notes & Limitations", ""])
    for note in report["limitations"]:
        lines.append(f"- {note}")
    lines.append("")
    return "\n".join(lines)


def run_baseline_error_analysis(
    *,
    bundle_path: str | Path | Mapping[str, Any] = DEFAULT_ROUND0_BUNDLE,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    split: str = DEFAULT_SPLIT,
    output_dir: str | Path | None = DEFAULT_OUTPUT_DIR,
    approval_path: str | Path = DEFAULT_APPROVAL_PATH,
    write_records_csv: bool = True,
) -> ErrorAnalysisResult:
    """Run baseline error analysis on an unchanged canonical bundle and split."""
    if split not in SPLIT_NAMES:
        raise DataValidationError(
            f"Unsupported split {split!r}; expected one of {SPLIT_NAMES}"
        )

    if isinstance(bundle_path, Mapping):
        bundle = validate_bundle(bundle_path)
        b_path_str: str | None = None
        sha_before: str | None = None
    elif isinstance(bundle_path, (str, Path)):
        b_path = Path(bundle_path)
        bundle = load_bundle(b_path)
        b_path_str = str(b_path)
        sha_before = sha256_file(b_path)
    else:
        raise BundleValidationError("bundle_path must be a file path or mapping")

    ds_dir = Path(dataset_dir)
    dataset_summary = verify_processed_dataset(ds_dir)
    frames = load_processed_splits(ds_dir)
    approval = approval_status(ds_dir, approval_path)

    frame = frames[split]
    messages = frame["message"].tolist()
    y_true = frame["label"].astype(str).astype(np.int64).to_numpy()
    categories = frame["category"].astype(str).tolist()
    sources = frame["source"].astype(str).tolist()
    record_ids = frame["record_id"].astype(str).tolist()

    X_split = extract_feature_matrix(messages)
    if X_split.shape != (len(frame), FEATURE_DIM) or X_split.dtype != np.float32:
        raise DataValidationError(
            f"Unexpected feature matrix shape for {split}: {X_split.shape} {X_split.dtype}"
        )

    threshold = float(bundle["threshold"])
    probs = predict_probability_matrix(X_split, bundle)
    preds, outcomes = _classify_outcomes(y_true, probs, threshold)

    overall_metrics = binary_metrics(y_true, probs, threshold)
    summary = _outcome_counts_and_percentages(y_true, preds)
    total_rows = summary["total_rows"]
    total_errors = summary["total_errors"]
    total_fp = summary["outcomes"]["fp"]["count"]
    total_fn = summary["outcomes"]["fn"]["count"]

    by_category = _group_error_breakdown(
        y_true,
        probs,
        preds,
        categories,
        threshold,
        total_errors_overall=total_errors,
        total_fp_overall=total_fp,
        total_fn_overall=total_fn,
    )
    by_source = _group_error_breakdown(
        y_true,
        probs,
        preds,
        sources,
        threshold,
        total_errors_overall=total_errors,
        total_fp_overall=total_fp,
        total_fn_overall=total_fn,
    )
    cat_source_groups = [f"{cat}::{src}" for cat, src in zip(categories, sources)]
    by_category_source = _group_error_breakdown(
        y_true,
        probs,
        preds,
        cat_source_groups,
        threshold,
        total_errors_overall=total_errors,
        total_fp_overall=total_fp,
        total_fn_overall=total_fn,
    )

    correct_mask = preds == y_true
    incorrect_mask = ~correct_mask
    prob_distributions = {
        "all": summarize_distribution(probs),
        "correct": summarize_distribution(probs[correct_mask]),
        "incorrect": summarize_distribution(probs[incorrect_mask]),
        "tp": summarize_distribution(probs[outcomes == "tp"]),
        "fp": summarize_distribution(probs[outcomes == "fp"]),
        "fn": summarize_distribution(probs[outcomes == "fn"]),
        "tn": summarize_distribution(probs[outcomes == "tn"]),
    }

    decile_bins = _build_probability_bins(
        y_true,
        probs,
        preds,
        _decile_bins(),
        total_rows=total_rows,
        total_errors=total_errors,
        total_fp=total_fp,
        total_fn=total_fn,
    )
    operational_bands = _build_probability_bins(
        y_true,
        probs,
        preds,
        _operational_bands(threshold),
        total_rows=total_rows,
        total_errors=total_errors,
        total_fp=total_fp,
        total_fn=total_fn,
    )

    peak_err_dec = max(decile_bins, key=lambda r: (r["errors"], r["total_rows"]))
    peak_fp_dec = max(decile_bins, key=lambda r: (r["fp"], r["total_rows"]))
    peak_fn_dec = max(decile_bins, key=lambda r: (r["fn"], r["total_rows"]))
    boundary_fp = int(((y_true == 0) & (probs >= threshold) & (probs < 0.5)).sum()) if threshold < 0.5 else 0

    char_lengths = np.asarray([len(m) for m in messages], dtype=np.int64)
    token_counts = np.asarray([len(tokenize(m)) for m in messages], dtype=np.int64)
    structural_stats: dict[str, Any] = {}
    for outc in OUTCOME_ORDER:
        mask = outcomes == outc
        structural_stats[outc] = {
            "count": int(mask.sum()),
            "zero_token_rows": int((token_counts[mask] == 0).sum()),
            "char_length": summarize_distribution(char_lengths[mask]),
            "token_count": summarize_distribution(token_counts[mask]),
        }

    sha_after: str | None = None
    if b_path_str is not None:
        sha_after = sha256_file(b_path_str)
        if sha_after != sha_before:
            raise BundleValidationError(
                f"Bundle SHA-256 changed during read-only error analysis: {sha_before} -> {sha_after}"
            )

    limitations = [
        "Labels in the processed merged dataset are source-provided and were not validated by the AI engine.",
        "Model predictions are screening signals only and not proof of fraud.",
        "Category metadata is limited to 'job_posting' and 'sms'; student-facing internship/course/certification subcategories are absent.",
        "uci_sms and india_sms contribute label 0 only in the merged dataset, so only false positives (not recall/AUC) are measurable on those sources.",
        "hoaxprotekt-hash-v1 tokenizes ASCII [a-z0-9]+ only; zero-token rows collapse to sigmoid(bias).",
        "No threshold tuning was performed here; the existing Round 0 bundle threshold was preserved.",
    ]

    report: dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "bundle": {
            "path": b_path_str,
            "sha256": sha_after,
            "sha256_unchanged": sha_before == sha_after if sha_before is not None else True,
            "format": bundle["format"],
            "format_version": int(bundle["format_version"]),
            "model_type": bundle["model_type"],
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "feature_dim": FEATURE_DIM,
            "dtype": bundle["dtype"],
            "threshold": threshold,
            "round": int(bundle["metadata"]["round"]),
            "created_by": str(bundle["metadata"]["created_by"]),
            "notes": str(bundle["metadata"].get("notes", "")),
        },
        "dataset": {
            "dataset_dir": str(ds_dir),
            "quality_report_sha256": dataset_summary["quality_report_sha256"],
            "total_rows_all_splits": dataset_summary["total_rows"],
            "duplicate_leakage": dataset_summary["duplicate_leakage"],
        },
        "dataset_approval": approval,
        "split": split,
        "overall_metrics": overall_metrics,
        "summary": summary,
        "by_category": by_category,
        "by_source": by_source,
        "by_category_source": by_category_source,
        "probability_distributions": prob_distributions,
        "confidence_bands": {
            "operational_bands": operational_bands,
            "decile_bins": decile_bins,
        },
        "error_concentration": {
            "peak_error_decile": peak_err_dec,
            "peak_fp_decile": peak_fp_dec,
            "peak_fn_decile": peak_fn_dec,
            "threshold_boundary_fp_count": boundary_fp,
            "threshold_boundary_fp_pct": _pct(boundary_fp, total_fp),
            "high_confidence_fp_ge_0_50_count": int(((y_true == 0) & (probs >= 0.5)).sum()),
            "high_confidence_fp_ge_0_50_pct": _pct(
                int(((y_true == 0) & (probs >= 0.5)).sum()), total_fp
            ),
            "high_confidence_fp_ge_0_80_count": int(((y_true == 0) & (probs >= 0.8)).sum()),
            "high_confidence_fp_ge_0_80_pct": _pct(
                int(((y_true == 0) & (probs >= 0.8)).sum()), total_fp
            ),
            "very_low_prob_fn_lt_0_10_count": int(((y_true == 1) & (probs < 0.1)).sum()),
            "very_low_prob_fn_lt_0_10_pct": _pct(
                int(((y_true == 1) & (probs < 0.1)).sum()), total_fn
            ),
        },
        "structural_stats_by_outcome": structural_stats,
        "limitations": limitations,
    }

    written_files: dict[str, Path] = {}
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        json_path = out / REPORT_JSON_FILENAME
        md_path = out / REPORT_MD_FILENAME
        _write_json(json_path, report)
        md_path.write_text(
            render_error_analysis_markdown(report), encoding="utf-8", newline="\n"
        )
        written_files["report_json"] = json_path
        written_files["report_md"] = md_path
        if write_records_csv:
            csv_path = out / RECORDS_CSV_FILENAME
            _write_records_csv(
                csv_path,
                record_ids=record_ids,
                y_true=y_true,
                probs=probs,
                preds=preds,
                outcomes=outcomes,
                categories=categories,
                sources=sources,
                char_lengths=char_lengths,
                token_counts=token_counts,
            )
            written_files["records_csv"] = csv_path

    # Sanity check: ensure classify_probability agrees with vectorized thresholding.
    if total_rows:
        sample_idx = 0
        assert classify_probability(float(probs[sample_idx]), threshold) == int(preds[sample_idx])

    return ErrorAnalysisResult(report=report, files=written_files)
