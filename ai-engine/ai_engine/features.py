"""Feature extraction for the Hoaxprotekt linear scam classifier (Phase 2).

This module is the Python reference implementation of ``hoaxprotekt-hash-v1`` as
specified in ``docs/model_spec.md`` and ``docs/weight_format.md``.  The matching
browser implementation lives in ``client/features.ts``; both implementations must
produce identical 2048-dimensional float32 vectors for the same input text.

Algorithm summary
-----------------
1. Unicode NFKC normalisation, then locale-independent lowercase.
2. ASCII tokens: maximal runs matching ``[a-z0-9]+``.
3. Keys: ``w1:<token>`` (word unigrams) and ``w2:<t1> <t2>`` (adjacent bigrams).
4. Value per distinct key with count ``c``: ``1 + ln(c)`` (sublinear TF).
5. Signed feature hashing with MurmurHash3 x86 32-bit (seed 0) into 2048
   buckets: ``bucket = h & 0x7FF``, sign ``+1`` when ``h & 1 == 0`` else ``-1``.
   Collisions accumulate their signed contributions.
6. L2 normalisation (zero vector stays zero), accumulating in double precision.
7. Cast the final vector to float32.

The MurmurHash3 x86 32-bit implementation below is pure Python so that feature
extraction has no dependency beyond NumPy and behaves identically on every
platform.  It is checked against reference ``mmh3`` values in the test suite.
"""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Iterable, Sequence

import numpy as np

FEATURE_SPEC_VERSION = "hoaxprotekt-hash-v1"
FEATURE_DIM = 2048
FEATURE_DTYPE = np.float32
HASH_SEED = 0

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# MurmurHash3 x86 32-bit constants (Austin Appleby's public-domain algorithm).
_C1 = 0xCC9E2D51
_C2 = 0x1B873593
_M = 0xFFFFFFFF

# Build the 2048-bucket mask from the spec constant (0x7FF == 2047).
_BUCKET_MASK = 0x7FF
assert _BUCKET_MASK == FEATURE_DIM - 1


def _rotl32(value: int, bits: int) -> int:
    value &= _M
    return ((value << bits) | (value >> (32 - bits))) & _M


def murmurhash3_x86_32(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """Return the unsigned 32-bit MurmurHash3 x86_32 digest of ``data``.

    This matches ``mmh3.hash(key, seed=seed, signed=False)`` for seed 0.
    """
    if not isinstance(seed, int):
        raise TypeError("seed must be an int")
    buf = bytes(data)
    length = len(buf)
    h1 = seed & _M

    nblocks = length // 4
    for index in range(nblocks):
        offset = index * 4
        k1 = int.from_bytes(buf[offset : offset + 4], "little")
        k1 = (k1 * _C1) & _M
        k1 = _rotl32(k1, 15)
        k1 = (k1 * _C2) & _M

        h1 ^= k1
        h1 = _rotl32(h1, 13)
        h1 = (h1 * 5 + 0xE6546B64) & _M

    tail_offset = nblocks * 4
    tail = buf[tail_offset:]
    if tail:
        k1 = 0
        # Little-endian tail assembly: earlier bytes occupy lower bits.
        for i in range(len(tail) - 1, -1, -1):
            k1 = (k1 << 8) | tail[i]
        k1 = (k1 * _C1) & _M
        k1 = _rotl32(k1, 15)
        k1 = (k1 * _C2) & _M
        h1 ^= k1

    h1 ^= length
    h1 ^= h1 >> 16
    h1 = (h1 * 0x85EBCA6B) & _M
    h1 ^= h1 >> 13
    h1 = (h1 * 0xC2B2AE35) & _M
    h1 ^= h1 >> 16
    return h1 & _M


def normalize_text(text: str) -> str:
    """Apply NFKC normalisation followed by lowercase."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    return unicodedata.normalize("NFKC", text).lower()


def tokenize(text: str) -> list[str]:
    """Split text into ASCII ``[a-z0-9]+`` tokens after NFKC + lowercase."""
    return _TOKEN_RE.findall(normalize_text(text))


def _key_weights(tokens: Sequence[str]) -> Iterable[tuple[str, float]]:
    """Yield ``(key, 1 + ln(count))`` for unigrams then bigrams.

    Iteration order is first-seen order, which the TypeScript implementation
    mirrors with JavaScript ``Map`` insertion order.  Both languages therefore
    accumulate bucket contributions in the same order.
    """
    unigrams: dict[str, int] = {}
    for token in tokens:
        unigrams[token] = unigrams.get(token, 0) + 1
    for token, count in unigrams.items():
        yield "w1:" + token, 1.0 + math.log(count)

    bigrams: dict[str, int] = {}
    for index in range(len(tokens) - 1):
        pair = tokens[index] + " " + tokens[index + 1]
        bigrams[pair] = bigrams.get(pair, 0) + 1
    for pair, count in bigrams.items():
        yield "w2:" + pair, 1.0 + math.log(count)


def extract_features(text: str) -> np.ndarray:
    """Extract the 2048-dimensional float32 feature vector for ``text``.

    Parameters
    ----------
    text:
        Raw message text.  Must be a ``str``; an empty string yields the zero
        vector.

    Returns
    -------
    numpy.ndarray
        A new, writable ``float32`` array of shape ``(2048,)``.
    """
    tokens = tokenize(text)

    # Accumulate in double precision; bucket index is h & 0x7FF.
    vector = [0.0] * FEATURE_DIM
    for key, value in _key_weights(tokens):
        h = murmurhash3_x86_32(key.encode("utf-8"), HASH_SEED)
        bucket = h & _BUCKET_MASK
        if h & 1:
            vector[bucket] -= value
        else:
            vector[bucket] += value

    # L2 normalise in ascending bucket order so Python and JavaScript agree on
    # floating-point summation order.  The zero vector stays zero.
    squared_sum = 0.0
    for value in vector:
        squared_sum += value * value
    if squared_sum > 0.0:
        norm = math.sqrt(squared_sum)
        vector = [value / norm for value in vector]

    result = np.asarray(vector, dtype=FEATURE_DTYPE).copy()
    result[result == 0] = FEATURE_DTYPE(0.0)
    return result


def extract_feature_matrix(messages: Iterable[str], *, dtype: np.dtype | type = FEATURE_DTYPE) -> np.ndarray:
    """Extract a 2-D ``[n_rows, 2048]`` feature matrix for an iterable of messages."""
    rows = [extract_features(message) for message in messages]
    if not rows:
        return np.zeros((0, FEATURE_DIM), dtype=dtype)
    return np.stack(rows, axis=0).astype(dtype, copy=False)
