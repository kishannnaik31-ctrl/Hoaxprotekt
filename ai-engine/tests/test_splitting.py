"""Tests for reproducible stratified splitting (synthetic data only)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_engine.errors import DataValidationError, SplitError
from ai_engine.schema import NORMALIZED_COLUMNS, SPLIT_NAMES
from ai_engine.splitting import SplitConfig, assign_splits, split_dataset, summarize_split


def _make_df(positives: int = 30, negatives: int = 30) -> pd.DataFrame:
    labels = [1] * positives + [0] * negatives
    rows = []
    for index, label in enumerate(labels, start=1):
        rows.append(
            {
                "record_id": f"id{index:04d}",
                "message": f"SYNTHETIC FIXTURE splitting message {index}",
                "label": label,
                "category": ["internship", "course", "certification"][index % 3],
                "source": "synthetic",
                "source_id": f"row:{index}",
                "raw_label": "scam" if label == 1 else "legit",
                "source_file": "synthetic.csv",
            }
        )
    return pd.DataFrame(rows, columns=list(NORMALIZED_COLUMNS[:-1]))


def test_default_config_uses_70_15_15_and_seed_42() -> None:
    config = SplitConfig()
    assert config.train_ratio == 0.70
    assert config.val_ratio == 0.15
    assert config.test_ratio == 0.15
    assert config.random_state == 42
    config.validate()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_ratio": 0.7, "val_ratio": 0.2, "test_ratio": 0.2},
        {"train_ratio": 1.0, "val_ratio": 0.0, "test_ratio": 0.0},
        {"train_ratio": -0.1, "val_ratio": 0.6, "test_ratio": 0.5},
        {"train_ratio": 1.2, "val_ratio": 0.1, "test_ratio": -0.3},
        {"train_ratio": float("nan"), "val_ratio": 0.5, "test_ratio": 0.5},
        {"random_state": -1},
        {"random_state": True},
        {"random_state": 2**32},
    ],
)
def test_invalid_split_config_raises(kwargs) -> None:
    with pytest.raises(DataValidationError):
        SplitConfig(**kwargs).validate()


def test_split_sizes_and_disjoint_complete_assignment() -> None:
    df = _make_df(30, 30)
    result = split_dataset(df)
    train, val, test = (result.splits[name] for name in SPLIT_NAMES)

    assert list(result.normalized.columns) == list(NORMALIZED_COLUMNS)
    assert len(train) + len(val) + len(test) == 60
    assert len(train) == 42 and len(val) == 9 and len(test) == 9
    all_ids = pd.concat([train, val, test])["record_id"].tolist()
    assert len(set(all_ids)) == 60
    assert set(all_ids) == set(df["record_id"])
    for name in SPLIT_NAMES:
        subset = result.normalized[result.normalized["split"] == name]
        assert subset["record_id"].tolist() == result.splits[name]["record_id"].tolist()
    # Row order inside each split follows the cleaned data order.
    for split_df in result.splits.values():
        assert split_df["record_id"].tolist() == sorted(split_df["record_id"].tolist())
    # Input frame is not mutated.
    assert "split" not in df.columns


def test_split_is_stratified_by_label() -> None:
    df = _make_df(100, 100)
    result = split_dataset(df)
    for name in SPLIT_NAMES:
        split = result.splits[name]
        positives = int((split["label"] == 1).sum())
        negatives = int((split["label"] == 0).sum())
        assert positives > 0 and negatives > 0
        assert abs(positives / len(split) - 0.5) <= 0.05
        assert result.summary[name]["label_counts"] == {"0": negatives, "1": positives}
        assert result.summary[name]["rows"] == len(split)


def test_default_seed_and_reproducibility() -> None:
    df = _make_df(40, 40)
    first = split_dataset(df, SplitConfig())
    second = split_dataset(df, SplitConfig(random_state=42))
    explicit = split_dataset(df, SplitConfig(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, random_state=42))
    for name in SPLIT_NAMES:
        assert first.splits[name]["record_id"].tolist() == second.splits[name]["record_id"].tolist()
        assert first.splits[name]["record_id"].tolist() == explicit.splits[name]["record_id"].tolist()
    assert first.summary == second.summary


def test_different_random_state_changes_assignment() -> None:
    df = _make_df(60, 60)
    default_assignment = assign_splits(df, SplitConfig(random_state=42))
    other_assignment = assign_splits(df, SplitConfig(random_state=7))
    assert default_assignment.tolist() != other_assignment.tolist()
    assert set(other_assignment) == {"train", "val", "test"}


def test_custom_ratios_are_respected() -> None:
    df = _make_df(50, 50)
    result = split_dataset(
        df, SplitConfig(train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_state=42)
    )
    assert [result.summary[name]["rows"] for name in SPLIT_NAMES] == [60, 20, 20]
    assert result.config.ratios == {"train": 0.6, "val": 0.2, "test": 0.2}


def test_single_class_dataset_raises_split_error() -> None:
    df = _make_df(20, 0)
    with pytest.raises(SplitError, match="requires both classes"):
        split_dataset(df)


def test_dataset_too_small_raises_split_error() -> None:
    df = _make_df(1, 1)
    with pytest.raises(SplitError):
        split_dataset(df)
    df_small = _make_df(2, 2)
    with pytest.raises(SplitError):
        split_dataset(df_small)


def test_missing_label_column_raises_split_error() -> None:
    df = _make_df(10, 10).drop(columns=["label"])
    with pytest.raises(SplitError, match="without a 'label' column"):
        split_dataset(df)


def test_non_binary_labels_raise_split_error() -> None:
    df = _make_df(10, 10)
    df.loc[0, "label"] = 2
    with pytest.raises(SplitError, match="non-binary"):
        split_dataset(df)


def test_empty_dataset_raises_split_error() -> None:
    df = _make_df(0, 0)
    with pytest.raises(SplitError, match="empty"):
        split_dataset(df)


def test_split_dataset_replaces_existing_split_column() -> None:
    df = _make_df(30, 30)
    df["split"] = "stale"
    result = split_dataset(df)
    assert set(result.normalized["split"]) == {"train", "val", "test"}
    assert "split" in df.columns  # input untouched


def test_summarize_split_counts() -> None:
    df = _make_df(3, 2)
    summary = summarize_split(df)
    assert summary["rows"] == 5
    assert summary["label_counts"] == {"0": 2, "1": 3}
    assert summary["positive_rate"] == 0.6
    assert sum(summary["category_counts"].values()) == 5
    assert summarize_split(_make_df(0, 0)) == {
        "rows": 0,
        "label_counts": {"0": 0, "1": 0},
        "positive_rate": 0.0,
        "category_counts": {},
    }
    assert np.isclose(summary["positive_rate"], 0.6)
