"""Tests for label normalisation (no real data involved)."""
from __future__ import annotations

import pytest

from ai_engine.errors import DataValidationError
from ai_engine.labels import (
    AMBIGUOUS_LABELS,
    DEFAULT_LABEL_ALIASES,
    build_label_map,
    label_key,
    normalize_raw_label,
    parse_label_overrides,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1", 1),
        (" 0 ", 0),
        ("Scam", 1),
        ("FRAUD", 1),
        ("Fraudulent", 1),
        ("fake", 1),
        ("phishing", 1),
        ("legit", 0),
        ("Legitimate", 0),
        ("ham", 0),
        ("benign", 0),
        ("safe", 0),
        ("real", 0),
        ("genuine", 0),
        ("non_scam", 0),
        ("not_scam", 0),
        ("1.0", 1),
        ("0.0", 0),
    ],
)
def test_default_aliases_resolve(raw: str, expected: int) -> None:
    assert build_label_map()[label_key(raw)] == expected


@pytest.mark.parametrize("alias", AMBIGUOUS_LABELS)
def test_ambiguous_labels_are_not_mapped_by_default(alias: str) -> None:
    mapping = build_label_map()
    assert alias not in mapping
    assert "spam" not in DEFAULT_LABEL_ALIASES


def test_label_key_is_trimmed_and_lowercased() -> None:
    assert label_key("  SpAm  ") == "spam"
    assert normalize_raw_label("  Scam  ") == "Scam"


@pytest.mark.parametrize("raw", ["", "   ", None])
def test_missing_labels_normalise_to_empty(raw) -> None:
    assert normalize_raw_label(raw) == ""
    assert label_key(raw) == ""
    assert build_label_map().get(label_key(raw)) is None


def test_explicit_overrides_are_applied_and_win() -> None:
    mapping = build_label_map({"spam": 0, " Bad ": 1, "ham": 0})
    assert mapping["spam"] == 0
    assert mapping["bad"] == 1
    assert mapping["ham"] == 0


def test_custom_map_without_defaults() -> None:
    mapping = build_label_map({"only": 1}, include_defaults=False)
    assert mapping == {"only": 1}


@pytest.mark.parametrize(
    "bad_overrides",
    [{"spam": 2}, {"spam": -1}, {"spam": True}, {"spam": "1"}, {" ": 0}, {"": 1}],
)
def test_invalid_override_values_raise(bad_overrides) -> None:
    with pytest.raises(DataValidationError):
        build_label_map(bad_overrides)


def test_parse_label_overrides() -> None:
    overrides = parse_label_overrides(["spam=0, foo=1", "bar = 0", " , "])
    assert overrides == {"spam": 0, "foo": 1, "bar": 0}
    assert parse_label_overrides(None) == {}


@pytest.mark.parametrize(
    "items",
    [["spam"], ["spam=2"], ["=1"], ["spam=yes"], ["spam=1", "SPAM=0"]],
)
def test_parse_label_overrides_rejects_invalid(items) -> None:
    with pytest.raises(DataValidationError):
        parse_label_overrides(items)
