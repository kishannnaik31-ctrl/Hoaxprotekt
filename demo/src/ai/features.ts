/**
 * Hoaxprotekt browser-side feature extraction (`hoaxprotekt-hash-v1`).
 *
 * TypeScript reference implementation that must match
 * `ai_engine/features.py` (Python reference) and the golden vectors in
 * `tests/golden/feature_golden_vectors.json`.
 *
 * Self-contained: no imports, no fitted vocabulary, no network access. The
 * message text never leaves the device.
 *
 * Algorithm (see docs/model_spec.md):
 *   1. Unicode NFKC normalisation, then locale-independent lowercase.
 *   2. Tokens: maximal runs matching [a-z0-9]+.
 *   3. Keys: `w1:<token>` and `w2:<token1> <token2>` (adjacent word bigrams).
 *   4. Value per distinct key with count c: 1 + ln(c) (sublinear TF).
 *   5. Signed MurmurHash3 x86 32-bit (seed 0) into 2048 buckets:
 *        bucket = h & 0x7FF, sign = +1 if (h & 1) === 0 else -1.
 *      Collisions accumulate their signed contributions.
 *   6. L2 normalisation in double precision (zero vector stays zero).
 *   7. Output: Float32Array of exactly 2048 values.
 */

export const FEATURE_SPEC_VERSION = "hoaxprotekt-hash-v1";
export const FEATURE_DIM = 2048;
export const HASH_SEED = 0;

const BUCKET_MASK = 0x7ff;
const C1 = 0xcc9e2d51;
const C2 = 0x1b873593;
const TEXT_ENCODER = new TextEncoder();

/**
 * MurmurHash3 x86 32-bit, returning an unsigned 32-bit integer.
 * Matches `mmh3.hash(key, seed, signed=False)` for the same UTF-8 bytes.
 */
export function murmurHash3X86_32(data: Uint8Array, seed: number = 0): number {
  const length = data.length;
  const nblocks = length >>> 2;
  let h1 = seed >>> 0;

  for (let i = 0; i < nblocks; i++) {
    const offset = i * 4;
    let k1 =
      data[offset] |
      (data[offset + 1] << 8) |
      (data[offset + 2] << 16) |
      (data[offset + 3] << 24);
    k1 = Math.imul(k1, C1);
    k1 = (k1 << 15) | (k1 >>> 17);
    k1 = Math.imul(k1, C2);

    h1 ^= k1;
    h1 = (h1 << 13) | (h1 >>> 19);
    h1 = (Math.imul(h1, 5) + 0xe6546b64) | 0;
  }

  const tailIndex = nblocks * 4;
  let k1 = 0;
  switch (length & 3) {
    case 3:
      k1 ^= data[tailIndex + 2] << 16;
    // falls through
    case 2:
      k1 ^= data[tailIndex + 1] << 8;
    // falls through
    case 1:
      k1 ^= data[tailIndex];
      k1 = Math.imul(k1, C1);
      k1 = (k1 << 15) | (k1 >>> 17);
      k1 = Math.imul(k1, C2);
      h1 ^= k1;
  }

  h1 ^= length;
  h1 ^= h1 >>> 16;
  h1 = Math.imul(h1, 0x85ebca6b);
  h1 ^= h1 >>> 13;
  h1 = Math.imul(h1, 0xc2b2ae35);
  h1 ^= h1 >>> 16;
  return h1 >>> 0;
}

/** Hash the UTF-8 encoding of a feature key with seed 0. */
export function hashKey(key: string): number {
  return murmurHash3X86_32(TEXT_ENCODER.encode(key), HASH_SEED);
}

/** NFKC-normalise and lowercase a message (same order as the Python reference). */
export function normalizeText(text: string): string {
  return text.normalize("NFKC").toLowerCase();
}

/** Split normalised text into ASCII [a-z0-9]+ tokens. */
export function tokenize(text: string): string[] {
  return normalizeText(text).match(/[a-z0-9]+/g) ?? [];
}

function addKey(vector: Float64Array, key: string, value: number): void {
  const hash = hashKey(key);
  const bucket = hash & BUCKET_MASK;
  if ((hash & 1) === 0) {
    vector[bucket] += value;
  } else {
    vector[bucket] -= value;
  }
}

/**
 * Extract the 2048-dimensional float32 feature vector for a message.
 * The input is never logged, stored or transmitted by this function.
 */
export function extractFeatures(text: string): Float32Array {
  if (typeof text !== "string") {
    throw new TypeError("text must be a string");
  }

  const tokens = tokenize(text);

  // Unigrams in first-seen order, then bigrams in first-seen order. This
  // mirrors the Python dict iteration order so bucket accumulation order and
  // therefore rounding match across languages.
  const unigrams = new Map<string, number>();
  for (const token of tokens) {
    unigrams.set(token, (unigrams.get(token) ?? 0) + 1);
  }
  const bigrams = new Map<string, number>();
  for (let i = 0; i + 1 < tokens.length; i++) {
    const pair = tokens[i] + " " + tokens[i + 1];
    bigrams.set(pair, (bigrams.get(pair) ?? 0) + 1);
  }

  const vector = new Float64Array(FEATURE_DIM);
  for (const [token, count] of unigrams) {
    addKey(vector, "w1:" + token, 1.0 + Math.log(count));
  }
  for (const [pair, count] of bigrams) {
    addKey(vector, "w2:" + pair, 1.0 + Math.log(count));
  }

  // L2 normalise in ascending bucket order (double precision).
  let squaredSum = 0.0;
  for (let i = 0; i < FEATURE_DIM; i++) {
    squaredSum += vector[i] * vector[i];
  }
  const norm = squaredSum > 0.0 ? Math.sqrt(squaredSum) : 0.0;

  const result = new Float32Array(FEATURE_DIM);
  if (norm > 0.0) {
    for (let i = 0; i < FEATURE_DIM; i++) {
      const value = vector[i] / norm;
      result[i] = value === 0 ? 0 : value;
    }
  }
  return result;
}
