"""Tests for canonical bundle validation, serialization and reference inference."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ai_engine.bundle import (
    BUNDLE_TOP_LEVEL_FIELDS,
    FORMAT,
    FORMAT_VERSION,
    MODEL_TYPE,
    build_bundle,
    classify_probability,
    load_bundle,
    parse_bundle_json,
    predict_probability,
    predict_probability_matrix,
    predict_text,
    save_bundle,
    serialize_bundle,
    validate_bundle,
)
from ai_engine.errors import BundleValidationError
from ai_engine.features import FEATURE_DIM, FEATURE_SPEC_VERSION, extract_features
from ai_engine.sanity_examples import (
    SANITY_EXAMPLES,
    SYNTHETIC_SANITY_NOTE,
    get_sanity_examples,
    run_sanity_predictions,
)

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _synthetic_bundle() -> dict:
    return json.loads((GOLDEN_DIR / "synthetic_test_bundle.json").read_text(encoding="utf-8"))


def _valid_kwargs() -> dict:
    return {
        "kernel": [0.0] * FEATURE_DIM,
        "bias": 0.0,
        "threshold": 0.5,
        "round": 0,
        "created_by": "training",
        "notes": "unit test synthetic bundle",
    }


def test_build_bundle_canonical_field_order_and_values() -> None:
    kernel = [float(i) / 10000.0 for i in range(FEATURE_DIM)]
    bundle = build_bundle(kernel, 0.123456789, threshold=0.4, round=2, created_by="fedavg", notes="n")
    assert isinstance(bundle, dict)
    assert list(bundle.keys()) == list(BUNDLE_TOP_LEVEL_FIELDS)
    assert list(bundle.keys()) == [
        "format",
        "format_version",
        "model_type",
        "feature_spec_version",
        "feature_dim",
        "dtype",
        "threshold",
        "weights",
        "metadata",
    ]
    assert list(bundle["weights"].keys()) == ["kernel", "bias"]
    assert bundle["format"] == FORMAT == "hoaxprotekt.linear-model"
    assert bundle["format_version"] == FORMAT_VERSION == 1
    assert bundle["model_type"] == MODEL_TYPE == "logistic_regression"
    assert bundle["feature_spec_version"] == FEATURE_SPEC_VERSION == "hoaxprotekt-hash-v1"
    assert bundle["feature_dim"] == 2048
    assert bundle["dtype"] == "float32"
    assert bundle["threshold"] == 0.4
    assert len(bundle["weights"]["kernel"]) == 2048
    assert bundle["weights"]["kernel"][123] == float(np.float32(kernel[123]))
    assert bundle["weights"]["bias"] == float(np.float32(0.123456789))
    assert bundle["metadata"] == {"round": 2, "created_by": "fedavg", "notes": "n"}
    assert "model_version" not in bundle


def test_build_bundle_accepts_keras_shapes_and_normalises_negative_zero() -> None:
    kernel = np.zeros((FEATURE_DIM, 1), dtype=np.float32)
    kernel[0, 0] = np.float32(-0.0)
    kernel[1, 0] = np.float32(1.5)
    bundle = build_bundle(kernel, np.float32(-0.0))
    assert bundle["weights"]["kernel"][0] == 0.0
    assert not math.copysign(1.0, bundle["weights"]["kernel"][0]) < 0
    assert bundle["weights"]["bias"] == 0.0
    assert not math.copysign(1.0, bundle["weights"]["bias"]) < 0
    assert bundle["weights"]["kernel"][1] == 1.5
    with pytest.raises(BundleValidationError, match="shape"):
        build_bundle(np.zeros((10, 10), dtype=np.float32), 0.0)


def test_build_bundle_rejects_bad_weights_and_threshold() -> None:
    base = _valid_kwargs()
    with pytest.raises(BundleValidationError, match="length 2048"):
        build_bundle(base["kernel"][:-1], 0.0)
    with pytest.raises(BundleValidationError, match="finite"):
        build_bundle([float("nan")] + base["kernel"][1:], 0.0)
    with pytest.raises(BundleValidationError, match="finite"):
        build_bundle([float("inf")] + base["kernel"][1:], 0.0)
    with pytest.raises(BundleValidationError, match="finite"):
        build_bundle(base["kernel"], float("nan"))
    with pytest.raises(BundleValidationError, match="finite"):
        build_bundle(base["kernel"], float("-inf"))
    with pytest.raises(BundleValidationError, match="float32 range"):
        build_bundle([1e300] + base["kernel"][1:], 0.0)
    with pytest.raises(BundleValidationError, match="float32 range"):
        build_bundle(base["kernel"], 1e300)
    with pytest.raises(BundleValidationError, match="finite"):
        build_bundle([True] + base["kernel"][1:], 0.0)  # bools are not weights
    with pytest.raises(BundleValidationError, match="finite"):
        build_bundle(["0.5"] + base["kernel"][1:], 0.0)
    for bad_threshold in (0, 1, -0.1, 1.1, float("nan"), float("inf"), True, "0.5", None):
        with pytest.raises(BundleValidationError, match="threshold"):
            build_bundle(base["kernel"], 0.0, threshold=bad_threshold)  # type: ignore[arg-type]


def test_validate_bundle_rejects_every_contract_violation() -> None:
    valid = _synthetic_bundle()
    assert validate_bundle(valid) == valid

    def mutated(**changes) -> dict:
        draft = copy.deepcopy(valid)
        for key, value in changes.items():
            draft[key] = value
        return draft

    cases = [
        ("not object", [], "JSON object"),
        ("wrong format", mutated(format="other"), "format"),
        ("wrong format version", mutated(format_version=2), "format_version"),
        ("bool format version", mutated(format_version=True), "format_version"),
        ("wrong model type", mutated(model_type="mlp"), "model_type"),
        ("wrong feature spec", mutated(feature_spec_version="hoaxprotekt-hash-v2"), "feature_spec_version"),
        ("wrong feature dim", mutated(feature_dim=1024), "feature_dim"),
        ("wrong dtype", mutated(dtype="float64"), "dtype"),
        ("threshold zero", mutated(threshold=0), "threshold"),
        ("threshold one", mutated(threshold=1), "threshold"),
        ("threshold nan", mutated(threshold=float("nan")), "threshold"),
        ("threshold str", mutated(threshold="0.5"), "threshold"),
        ("unknown top level", mutated(model_version=1), "unknown top-level"),
    ]
    for name, bundle, pattern in cases:
        with pytest.raises(BundleValidationError, match=pattern):
            validate_bundle(bundle)

    for field in ("format", "format_version", "threshold", "weights", "metadata"):
        draft = copy.deepcopy(valid)
        del draft[field]
        with pytest.raises(BundleValidationError, match="missing required field"):
            validate_bundle(draft)

    def weights_mut(change) -> dict:
        draft = copy.deepcopy(valid)
        change(draft["weights"])
        return draft

    weights_cases = [
        ("weights not object", mutated(weights=[]), "weights must be an object"),
        ("missing kernel", weights_mut(lambda w: w.pop("kernel")), "kernel"),
        ("missing bias", weights_mut(lambda w: w.pop("bias")), "bias"),
        ("short kernel", weights_mut(lambda w: w.__setitem__("kernel", w["kernel"][:-1])), "length 2048"),
        ("long kernel", weights_mut(lambda w: w["kernel"].append(0.0)), "length 2048"),
        ("kernel nan", weights_mut(lambda w: w["kernel"].__setitem__(5, float("nan"))), "finite"),
        ("kernel inf", weights_mut(lambda w: w["kernel"].__setitem__(5, float("inf"))), "finite"),
        ("kernel str", weights_mut(lambda w: w["kernel"].__setitem__(5, "0.5")), "finite"),
        ("kernel none", weights_mut(lambda w: w["kernel"].__setitem__(5, None)), "finite"),
        ("kernel bool", weights_mut(lambda w: w["kernel"].__setitem__(5, True)), "finite"),
        ("bias nan", weights_mut(lambda w: w.__setitem__("bias", float("nan"))), "bias"),
        ("bias inf", weights_mut(lambda w: w.__setitem__("bias", float("inf"))), "bias"),
        ("bias str", weights_mut(lambda w: w.__setitem__("bias", "0.1")), "bias"),
        ("bias none", weights_mut(lambda w: w.__setitem__("bias", None)), "bias"),
        ("unknown weights key", weights_mut(lambda w: w.__setitem__("extra", 1.0)), "unknown"),
    ]
    for name, bundle, pattern in weights_cases:
        with pytest.raises(BundleValidationError, match=pattern):
            validate_bundle(bundle)

    metadata_cases = [
        ("metadata not object", mutated(metadata=[]), "metadata"),
        ("round missing", mutated(metadata={"created_by": "training"}), "round"),
        ("round negative", mutated(metadata={"round": -1, "created_by": "training"}), "round"),
        ("round float", mutated(metadata={"round": 1.5, "created_by": "training"}), "round"),
        ("round bool", mutated(metadata={"round": True, "created_by": "training"}), "round"),
        ("created_by bad", mutated(metadata={"round": 0, "created_by": "user"}), "created_by"),
        ("notes non-str", mutated(metadata={"round": 0, "created_by": "training", "notes": 1}), "notes"),
    ]
    for name, bundle, pattern in metadata_cases:
        with pytest.raises(BundleValidationError, match=pattern):
            validate_bundle(bundle)


def test_validate_bundle_does_not_mutate_and_returns_copy() -> None:
    valid = _synthetic_bundle()
    before = copy.deepcopy(valid)
    normalized = validate_bundle(valid)
    normalized["weights"]["kernel"][0] = 999.0
    normalized["metadata"]["notes"] = "changed"
    assert valid == before


def test_validate_bundle_preserves_extra_metadata_fields() -> None:
    draft = _synthetic_bundle()
    draft["metadata"]["extra"] = {"source": "unit-test", "tags": ["a", "b"], "count": 2}
    normalized = validate_bundle(draft)
    assert normalized["metadata"]["extra"] == {
        "source": "unit-test",
        "tags": ["a", "b"],
        "count": 2,
    }
    for bad_extra in (float("nan"), float("inf"), {"nested": float("-inf")}, object(), {1: "non-str"}):
        draft = _synthetic_bundle()
        draft["metadata"]["extra"] = bad_extra
        with pytest.raises(BundleValidationError):
            validate_bundle(draft)


def test_json_parse_rejects_non_finite_and_duplicate_keys() -> None:
    with pytest.raises(BundleValidationError):
        parse_bundle_json('{"format": "x", "threshold": NaN}')
    with pytest.raises(BundleValidationError):
        parse_bundle_json('{"format": "x", "threshold": Infinity}')
    with pytest.raises(BundleValidationError, match="duplicate JSON key"):
        parse_bundle_json('{"format": "a", "format": "b"}')


def test_save_load_roundtrip_is_deterministic_and_strict(tmp_path) -> None:
    bundle = _synthetic_bundle()
    path = tmp_path / "nested" / "model_bundle.json"
    save_bundle(bundle, path)
    first = path.read_bytes()
    assert first.endswith(b"\n") and b"\r\n" not in first
    loaded = load_bundle(path)
    assert loaded == validate_bundle(bundle)
    assert serialize_bundle(loaded).encode("utf-8") == first
    save_bundle(loaded, path)
    assert path.read_bytes() == first
    # No NaN / Infinity text appears in the JSON.
    text = first.decode("utf-8")
    assert "NaN" not in text and "Infinity" not in text
    assert "SYNTHETIC" in loaded["metadata"]["notes"]  # note is fixture metadata, no user text


def test_load_bundle_reports_missing_and_malformed_files(tmp_path) -> None:
    with pytest.raises(BundleValidationError, match="not found"):
        load_bundle(tmp_path / "absent.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(BundleValidationError, match="Invalid model bundle JSON"):
        load_bundle(bad)
    bad.write_text('{"format": NaN}', encoding="utf-8")
    with pytest.raises(BundleValidationError):
        load_bundle(bad)


def test_reference_probability_matches_formula_and_matrix() -> None:
    bundle = _synthetic_bundle()
    features = extract_features("Pay the registration fee now")
    kernel = np.asarray(bundle["weights"]["kernel"], dtype=np.float64)
    expected = 1.0 / (1.0 + math.exp(-(float(np.dot(features.astype(np.float64), kernel)) + bundle["weights"]["bias"])))
    probability = predict_probability(features, bundle)
    assert math.isclose(probability, expected, rel_tol=1e-12, abs_tol=1e-12)
    assert 0.0 <= probability <= 1.0
    matrix = np.stack([features, extract_features(""), extract_features("apply now")])
    vectorised = predict_probability_matrix(matrix, bundle)
    assert vectorised.shape == (3,)
    for index in range(3):
        assert abs(vectorised[index] - predict_probability(matrix[index], bundle)) <= 1e-12
    # Zero features yield sigmoid(bias).
    expected_zero = 1.0 / (1.0 + math.exp(-bundle["weights"]["bias"]))
    assert abs(predict_probability(np.zeros(2048, dtype=np.float32), bundle) - expected_zero) < 1e-12


def test_reference_inference_rejects_invalid_features() -> None:
    bundle = _synthetic_bundle()
    with pytest.raises(BundleValidationError, match="length 2048"):
        predict_probability([0.0] * 10, bundle)
    with pytest.raises(BundleValidationError, match="finite"):
        predict_probability([float("nan")] + [0.0] * 2047, bundle)
    with pytest.raises(BundleValidationError, match="shape"):
        predict_probability_matrix(np.zeros((2, 10)), bundle)


def test_classify_threshold_is_inclusive_and_validated() -> None:
    assert classify_probability(0.535, 0.535) == 1
    assert classify_probability(0.5349999, 0.535) == 0
    assert classify_probability(0.0, 0.5) == 0
    assert classify_probability(1.0, 0.5) == 1
    for bad_p in (float("nan"), -0.1, 1.1, "0.5"):
        with pytest.raises(BundleValidationError):
            classify_probability(bad_p, 0.5)  # type: ignore[arg-type]
    for bad_t in (0.0, 1.0, float("nan"), "0.5"):
        with pytest.raises(BundleValidationError):
            classify_probability(0.5, bad_t)  # type: ignore[arg-type]


def test_predict_text_matches_golden_inference_vectors() -> None:
    golden = json.loads((GOLDEN_DIR / "inference_golden_vectors.json").read_text(encoding="utf-8"))
    assert "synthetic" in golden["note"].lower()
    bundle = _synthetic_bundle()
    assert golden["weights"] == bundle["weights"]
    assert golden["threshold"] == bundle["threshold"]
    for case in golden["cases"]:
        probability, label = predict_text(case["text"], bundle)
        assert abs(probability - case["expected_probability"]) <= 1e-12
        assert label == case["expected_label"]
        assert label == classify_probability(probability, bundle["threshold"])


def test_sanity_examples_are_synthetic_and_runnable_on_test_bundle() -> None:
    assert "synthetic" in SYNTHETIC_SANITY_NOTE.lower()
    examples = get_sanity_examples()
    assert examples == [dict(item) for item in SANITY_EXAMPLES]
    assert examples is not SANITY_EXAMPLES
    names = {item["name"] for item in examples}
    assert {
        "legit_internship",
        "fake_internship_fee",
        "placement_guarantee",
        "fake_certification",
        "legit_course_ad",
        "phishing_credentials",
        "empty_message",
        "punctuation_only",
    } <= names
    bundle = _synthetic_bundle()
    results = run_sanity_predictions(bundle)
    assert len(results) == len(examples)
    for result in results:
        assert set(result) == {"name", "category", "probability", "threshold", "label"}
        assert 0.0 <= result["probability"] <= 1.0
        assert result["threshold"] == bundle["threshold"]
        assert result["label"] == classify_probability(result["probability"], bundle["threshold"])
        assert "text" not in result  # raw text is never echoed
    # Empty/punctuation examples produce the zero feature vector -> sigmoid(bias).
    zero_probability = 1.0 / (1.0 + math.exp(-bundle["weights"]["bias"]))
    for name in ("empty_message", "punctuation_only"):
        item = next(result for result in results if result["name"] == name)
        assert abs(item["probability"] - zero_probability) < 1e-12
    # Deterministic.
    assert run_sanity_predictions(bundle) == results


def test_bundle_contains_no_user_text_or_model_version_field() -> None:
    bundle = _synthetic_bundle()
    text = serialize_bundle(bundle)
    assert "model_version" not in text
    assert "SYNTHETIC FIXTURE" not in text
    raw_bundle_keys = list(json.loads(text).keys())
    assert raw_bundle_keys == list(BUNDLE_TOP_LEVEL_FIELDS)
    # No extra hash/checksum field is embedded: format v1 has none.
    assert "sha256" not in raw_bundle_keys
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert len(digest) == 64
