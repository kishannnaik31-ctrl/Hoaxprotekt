"""Tests for the Phase 2 Python feature extractor (hoaxprotekt-hash-v1)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from ai_engine.features import (
    FEATURE_DIM,
    FEATURE_DTYPE,
    FEATURE_SPEC_VERSION,
    HASH_SEED,
    extract_feature_matrix,
    extract_features,
    murmurhash3_x86_32,
    normalize_text,
    tokenize,
)

GOLDEN_PATH = Path(__file__).resolve().parent / "golden" / "feature_golden_vectors.json"


def test_contract_constants() -> None:
    assert FEATURE_SPEC_VERSION == "hoaxprotekt-hash-v1"
    assert FEATURE_DIM == 2048
    assert FEATURE_DTYPE == np.float32
    assert HASH_SEED == 0


def test_murmurhash3_matches_known_reference_values() -> None:
    # Known mmh3.hash(value, seed=0, signed=False) values.
    assert murmurhash3_x86_32(b"", 0) == 0
    assert murmurhash3_x86_32(b"foo", 0) == 4138058784
    assert murmurhash3_x86_32(b"hello", 0) == 613153351
    assert murmurhash3_x86_32(b"hello, world!", 0) == 3967868818
    # Multi-block inputs and UTF-8 bytes.
    assert murmurhash3_x86_32("café".encode("utf-8"), 0) == 605818632
    # Different seeds change the digest; result is always unsigned 32-bit.
    assert murmurhash3_x86_32(b"hello", 1) != murmurhash3_x86_32(b"hello", 0)
    for value in (b"", b"a", b"ab", b"abc", b"abcd", b"abcde", b"x" * 100):
        digest = murmurhash3_x86_32(value, 0)
        assert isinstance(digest, int) and 0 <= digest <= 0xFFFFFFFF


def test_murmurhash3_cross_check_with_mmh3_when_available() -> None:
    mmh3 = pytest.importorskip("mmh3")
    samples = [
        b"",
        b"a",
        b"ab",
        b"abc",
        b"abcd",
        b"abcde",
        b"foo",
        b"hello",
        b"hello, world!",
        b"w1:verify",
        b"w2:verify account",
        "café".encode("utf-8"),
        b"x" * 257,
        bytes(range(256)),
    ]
    for sample in samples:
        assert murmurhash3_x86_32(sample, 0) == mmh3.hash(sample, 0, signed=False), sample
        assert murmurhash3_x86_32(sample, 7) == mmh3.hash(sample, 7, signed=False), sample


def test_normalize_and_tokenize_follow_spec() -> None:
    assert normalize_text("HeLLo") == "hello"
    assert normalize_text("ＡＰＰＬＹ") == "apply"
    assert tokenize("") == []
    assert tokenize("!!! ... --- ???") == []
    assert tokenize("Hello, WORLD! 123") == ["hello", "world", "123"]
    assert tokenize("apply...now, apply--now; apply\nnow") == [
        "apply",
        "now",
        "apply",
        "now",
        "apply",
        "now",
    ]
    assert tokenize("Café naïve") == ["caf", "na", "ve"]
    assert tokenize("नमस्ते दुनिया 你好世界") == []
    assert tokenize("Mixed_Case-2026") == ["mixed", "case", "2026"]


def test_extract_features_shape_dtype_and_normalisation() -> None:
    features = extract_features("Verify ACCOUNT now verify account")
    assert isinstance(features, np.ndarray)
    assert features.shape == (2048,)
    assert features.dtype == np.float32
    norm = float(np.sqrt(np.dot(features.astype(np.float64), features.astype(np.float64))))
    assert abs(norm - 1.0) < 1e-6
    # Writable fresh array: mutating one result must not affect the next call.
    again = extract_features("Verify ACCOUNT now verify account")
    assert np.array_equal(features, again)
    features[0] = 123.0
    assert not np.array_equal(features, again)


def test_zero_inputs_produce_zero_vector() -> None:
    for text in ("", "   \t\n ", "!!! ... ??? ---", "नमस्ते दुनिया 你好世界", "😀😀😀"):
        features = extract_features(text)
        assert features.shape == (2048,)
        assert features.dtype == np.float32
        assert np.all(features == 0)
        assert not np.any(np.signbit(features))


def test_manual_hash_bucket_sign_and_sublinear_tf() -> None:
    # Single token: key "w1:verify", value 1 + ln(1) = 1.
    h = murmurhash3_x86_32(b"w1:verify", 0)
    bucket = h & 0x7FF
    sign = 1.0 if (h & 1) == 0 else -1.0
    features = extract_features("verify")
    expected = np.zeros(2048, dtype=np.float64)
    expected[bucket] = sign * 1.0
    expected = (expected / np.sqrt(np.dot(expected, expected))).astype(np.float32)
    assert np.array_equal(features, expected)

    # Repeated token: unigram weight 1 + ln(3) for count 3 and bigram weight
    # 1 + ln(2) for count 2; both accumulate before L2 normalisation.
    features3 = extract_features("verify verify verify")
    expected3 = np.zeros(2048, dtype=np.float64)
    for key, value in (
        ("w1:verify", 1.0 + np.log(3.0)),
        ("w2:verify verify", 1.0 + np.log(2.0)),
    ):
        h3 = murmurhash3_x86_32(key.encode("utf-8"), 0)
        expected3[h3 & 0x7FF] += value if (h3 & 1) == 0 else -value
    expected3 = (expected3 / np.sqrt(np.dot(expected3, expected3))).astype(np.float32)
    assert np.array_equal(features3, expected3)
    assert np.count_nonzero(features3) == 2
    norm3 = float(np.sqrt(np.dot(features3.astype(np.float64), features3.astype(np.float64))))
    assert abs(norm3 - 1.0) < 1e-6


def test_bigrams_and_punctuation_spanning() -> None:
    # Bigram "w2:apply now" must contribute; punctuation is only a separator.
    assert np.array_equal(extract_features("apply now"), extract_features("apply...now!"))
    h_uni_apply = murmurhash3_x86_32(b"w1:apply", 0)
    h_uni_now = murmurhash3_x86_32(b"w1:now", 0)
    h_bi = murmurhash3_x86_32(b"w2:apply now", 0)
    features = extract_features("apply now")
    for h in (h_uni_apply, h_uni_now, h_bi):
        assert features[h & 0x7FF] != 0
    # Bigram and unigram keys are namespaced differently.
    features_single = extract_features("apply")
    assert not np.array_equal(features_single, extract_features("apply now"))


def test_hash_collision_accumulates_with_same_sign_as_v1_formula() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    collision = golden["hash_collision"]
    bucket = collision["bucket"]
    first, second = collision["tokens"]
    assert collision["signs"][0] == collision["signs"][1]
    value_a = extract_features(first)[bucket]
    value_b = extract_features(second)[bucket]
    assert value_a != 0 and value_b != 0 and np.sign(value_a) == np.sign(value_b)
    # Both tokens hash into the same bucket and their contributions add before
    # L2 normalisation (the bigram key also contributes its own bucket).
    combined = extract_features(f"{first} {second}")
    unnormalised = np.zeros(2048, dtype=np.float64)
    for key in (f"w1:{first}", f"w1:{second}", f"w2:{first} {second}"):
        h = murmurhash3_x86_32(key.encode("utf-8"), 0)
        unnormalised[h & 0x7FF] += 1.0 if (h & 1) == 0 else -1.0
    expected = (unnormalised / np.sqrt(np.dot(unnormalised, unnormalised))).astype(np.float32)
    assert np.allclose(combined, expected, rtol=1e-6, atol=1e-7)
    assert np.sign(combined[bucket]) == np.sign(value_a)
    # The two single-token contributions sum to 2 * sign before normalisation.
    assert np.isclose(float(unnormalised[bucket]), float(np.sign(value_a)) * 2.0)
    # Under v1, bucket parity determines the sign: even buckets are positive.
    for index in range(0, 2048, 37):
        features = extract_features(f"t{index}")
        nonzero = np.nonzero(features)[0]
        for bucket_index in nonzero:
            if bucket_index % 2 == 1:
                assert features[bucket_index] < 0
            else:
                assert features[bucket_index] > 0


def test_golden_vectors_match_bit_for_bit() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    assert golden["feature_spec_version"] == FEATURE_SPEC_VERSION
    assert golden["feature_dim"] == FEATURE_DIM
    assert golden["seed"] == 0
    for check in golden["hash_checks"]:
        data = bytes.fromhex(check["utf8_hex"])
        assert data == check["text"].encode("utf-8")
        assert murmurhash3_x86_32(data, 0) == check["unsigned"], check["text"]
    assert len(golden["cases"]) >= 14
    for case in golden["cases"]:
        features = extract_features(case["text"])
        expected = np.zeros(2048, dtype=np.float32)
        for index, value in case["nonzero"]:
            expected[int(index)] = np.float32(value)
        assert np.array_equal(features, expected), case["name"]
        assert hashlib.sha256(features.astype("<f4").tobytes()).hexdigest() == case[
            "sha256_float32_le"
        ], case["name"]
        assert int(np.count_nonzero(features)) == case["nonzero_count"]


def test_golden_cases_cover_required_input_families() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    names = {case["name"] for case in golden["cases"]}
    required = {
        "empty",
        "punctuation_only",
        "repeated_words",
        "mixed_case",
        "url_and_email",
        "numbers_and_currency",
        "accented_characters",
        "emoji",
        "long_message",
        "collision_same_bucket",
        "collision_accumulation",
    }
    assert required <= names
    long_case = next(case for case in golden["cases"] if case["name"] == "long_message")
    assert len(long_case["text"]) > 2000
    assert long_case["nonzero_count"] > 100


def test_extract_feature_matrix_shape_and_empty() -> None:
    matrix = extract_feature_matrix(["apply now", "", "verify account"])
    assert matrix.shape == (3, 2048)
    assert matrix.dtype == np.float32
    assert np.array_equal(matrix[0], extract_features("apply now"))
    assert np.all(matrix[1] == 0)
    empty = extract_feature_matrix([])
    assert empty.shape == (0, 2048)
    assert empty.dtype == np.float32


def test_non_string_input_is_rejected() -> None:
    for value in (None, 123, b"bytes", ["text"]):
        with pytest.raises(TypeError):
            extract_features(value)  # type: ignore[arg-type]
