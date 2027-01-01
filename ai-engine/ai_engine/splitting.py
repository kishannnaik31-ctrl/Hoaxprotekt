"""Reproducible stratified train / validation / test splitting.

The split is a two-step stratified scikit-learn ``train_test_split`` with
``shuffle=True`` and ``random_state=42`` by default:

1. train vs. temporary (validation + test), stratified by ``label``;
2. temporary vs. validation vs. test, also stratified by ``label``.

The output preserves the cleaned row order inside each split. Any split problem
(too few rows, only one class) raises ``SplitError`` before anything is written.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .errors import DataValidationError, SplitError
from .schema import NORMALIZED_COLUMNS, SPLIT_NAMES


@dataclass(frozen=True)
class SplitConfig:
    """Split configuration. Defaults: 70/15/15 with random_state=42."""

    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_state: int = 42

    def validate(self) -> None:
        for name, value in (
            ("train_ratio", self.train_ratio),
            ("val_ratio", self.val_ratio),
            ("test_ratio", self.test_ratio),
        ):
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(float(value)):
                raise DataValidationError(f"{name} must be a finite number, got {value!r}")
            if not 0 < float(value) < 1:
                raise DataValidationError(
                    f"{name} must be strictly between 0 and 1, got {value!r}"
                )
        total = float(self.train_ratio) + float(self.val_ratio) + float(self.test_ratio)
        if abs(total - 1.0) > 1e-6:
            raise DataValidationError(
                f"Split ratios must sum to 1.0; got train+val+test={total!r}"
            )
        if (
            isinstance(self.random_state, bool)
            or not isinstance(self.random_state, Integral)
            or int(self.random_state) < 0
        ):
            raise DataValidationError(
                f"random_state must be a non-negative integer, got {self.random_state!r}"
            )
        if int(self.random_state) > 2**32 - 1:
            raise DataValidationError("random_state is too large for scikit-learn (max 2**32 - 1)")

    @property
    def ratios(self) -> dict[str, float]:
        return {
            "train": float(self.train_ratio),
            "val": float(self.val_ratio),
            "test": float(self.test_ratio),
        }


@dataclass
class SplitResult:
    normalized: pd.DataFrame
    splits: dict[str, pd.DataFrame]
    summary: dict[str, dict[str, Any]]
    config: SplitConfig


def summarize_split(df: pd.DataFrame) -> dict[str, Any]:
    """Return counts, positive rate and category counts for one split."""
    rows = int(len(df))
    label_counts = {"0": 0, "1": 0}
    category_counts: dict[str, int] = {}
    if rows:
        counts = df["label"].astype(int).value_counts()
        label_counts = {"0": int(counts.get(0, 0)), "1": int(counts.get(1, 0))}
        for category, count in df["category"].value_counts().sort_index().items():
            category_counts[str(category)] = int(count)
    positive = label_counts["1"]
    return {
        "rows": rows,
        "label_counts": label_counts,
        "positive_rate": round(positive / rows, 6) if rows else 0.0,
        "category_counts": category_counts,
    }


def assign_splits(df: pd.DataFrame, config: SplitConfig | None = None) -> pd.Series:
    """Assign each row to ``train``/``val``/``test`` reproducibly."""
    cfg = config or SplitConfig()
    cfg.validate()
    if "label" not in df.columns:
        raise SplitError("Cannot split data without a 'label' column")
    labels = df["label"].astype(int).to_numpy()
    n_rows = len(labels)
    if n_rows == 0:
        raise SplitError("Cannot split an empty dataset")

    unique = sorted(int(v) for v in np.unique(labels))
    unknown = [v for v in unique if v not in (0, 1)]
    if unknown:
        raise SplitError(f"Cannot split data with non-binary labels: {unknown}")
    counts = {k: int((labels == k).sum()) for k in (0, 1)}
    missing_classes = [k for k, count in counts.items() if count == 0]
    if missing_classes:
        present = [k for k, count in counts.items() if count > 0]
        raise SplitError(
            "Stratified split requires both classes 0 and 1; found only "
            f"class(es) {present} (counts: {counts})"
        )

    try:
        train_idx, temp_idx = train_test_split(
            np.arange(n_rows),
            test_size=float(cfg.val_ratio) + float(cfg.test_ratio),
            random_state=int(cfg.random_state),
            shuffle=True,
            stratify=labels,
        )
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=float(cfg.test_ratio) / (float(cfg.val_ratio) + float(cfg.test_ratio)),
            random_state=int(cfg.random_state),
            shuffle=True,
            stratify=labels[temp_idx],
        )
    except ValueError as exc:
        raise SplitError(
            "Dataset is too small for a 3-way stratified split with ratios "
            f"{cfg.ratios} (class counts: {counts}). Add more rows per class or "
            f"adjust the ratios. Underlying error: {exc}"
        ) from exc

    assignment = np.empty(n_rows, dtype=object)
    assignment[train_idx] = "train"
    assignment[val_idx] = "val"
    assignment[test_idx] = "test"
    series = pd.Series(assignment, index=df.index, name="split")

    for split_name in SPLIT_NAMES:
        subset = labels[series.to_numpy() == split_name]
        if subset.size == 0:
            raise SplitError(
                f"Split {split_name!r} would be empty with ratios {cfg.ratios}; adjust ratios"
            )
        if not (subset == 1).any() or not (subset == 0).any():
            raise SplitError(
                f"Split {split_name!r} would not contain both classes with class counts "
                f"{counts} and ratios {cfg.ratios}"
            )
    return series


def split_dataset(df: pd.DataFrame, config: SplitConfig | None = None) -> SplitResult:
    """Add a ``split`` column and return normalized data, split frames and summary."""
    cfg = config or SplitConfig()
    cfg.validate()
    if "split" in df.columns:
        df = df.drop(columns=["split"])
    normalized = df.copy()
    normalized["split"] = assign_splits(normalized, cfg)
    missing_cols = [col for col in NORMALIZED_COLUMNS if col not in normalized.columns]
    if missing_cols:
        raise SplitError(f"Cannot build normalized dataset; missing columns: {missing_cols}")
    normalized = normalized[list(NORMALIZED_COLUMNS)].reset_index(drop=True)
    splits = {
        name: normalized[normalized["split"] == name].reset_index(drop=True)
        for name in SPLIT_NAMES
    }
    summary = {name: summarize_split(splits[name]) for name in SPLIT_NAMES}
    return SplitResult(normalized=normalized, splits=splits, summary=summary, config=cfg)
