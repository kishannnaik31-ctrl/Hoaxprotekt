import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import path from "node:path";
import { fileURLToPath } from "node:url";

import {
  extractFeatures,
  hashKey,
  murmurHash3X86_32,
  tokenize,
  normalizeText,
  FEATURE_DIM,
  FEATURE_SPEC_VERSION,
  HASH_SEED,
} from "../features.ts";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const GOLDEN_PATH = path.resolve(HERE, "../../tests/golden/feature_golden_vectors.json");

interface GoldenCase {
  name: string;
  text: string;
  nonzero_count: number;
  nonzero: [number, number][];
  sha256_float32_le: string;
}

interface GoldenFile {
  feature_spec_version: string;
  feature_dim: number;
  dtype: string;
  hash: string;
  seed: number;
  hash_checks: { text: string; utf8_hex: string; unsigned: number }[];
  hash_collision: {
    tokens: string[];
    keys: string[];
    hashes: number[];
    bucket: number;
    signs: number[];
    same_bucket: boolean;
    opposite_sign_collision_possible: boolean;
  };
  cases: GoldenCase[];
}

const golden = JSON.parse(readFileSync(GOLDEN_PATH, "utf8")) as GoldenFile;
const encoder = new TextEncoder();

function sha256Float32Le(values: Float32Array): string {
  const bytes = new Uint8Array(values.length * 4);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < values.length; i++) {
    view.setFloat32(i * 4, values[i], true);
  }
  return createHash("sha256").update(bytes).digest("hex");
}

test("golden file metadata matches the v1 feature contract", () => {
  assert.equal(FEATURE_SPEC_VERSION, "hoaxprotekt-hash-v1");
  assert.equal(FEATURE_DIM, 2048);
  assert.equal(HASH_SEED, 0);
  assert.equal(golden.feature_spec_version, FEATURE_SPEC_VERSION);
  assert.equal(golden.feature_dim, FEATURE_DIM);
  assert.equal(golden.dtype, "float32");
  assert.equal(golden.hash, "murmurhash3_x86_32");
  assert.equal(golden.seed, 0);
  assert.ok(golden.cases.length >= 14);
});

test("MurmurHash3 x86 32-bit matches reference values and golden hash checks", () => {
  // Independently known mmh3.hash(value, seed=0, signed=False) digests.
  assert.equal(murmurHash3X86_32(encoder.encode(""), 0), 0);
  assert.equal(murmurHash3X86_32(encoder.encode("foo"), 0), 4138058784);
  assert.equal(murmurHash3X86_32(encoder.encode("hello"), 0), 613153351);
  assert.equal(murmurHash3X86_32(encoder.encode("hello, world!"), 0), 3967868818);

  for (const check of golden.hash_checks) {
    const bytes = encoder.encode(check.text);
    assert.equal(
      Buffer.from(bytes).toString("hex"),
      check.utf8_hex,
      `utf8 hex ${check.text}`
    );
    assert.equal(murmurHash3X86_32(bytes, golden.seed), check.unsigned, check.text);
    assert.equal(hashKey(check.text), check.unsigned, check.text);
  }
});

test("tokenization follows NFKC + lowercase + ASCII [a-z0-9]+", () => {
  assert.deepEqual(tokenize(""), []);
  assert.deepEqual(tokenize("!!! ..."), []);
  assert.deepEqual(tokenize("Hello, WORLD! 123"), ["hello", "world", "123"]);
  assert.deepEqual(tokenize("apply...now"), ["apply", "now"]);
  assert.deepEqual(tokenize("ＡＰＰＬＹ　ＮＯＷ　１２３"), ["apply", "now", "123"]);
  assert.deepEqual(tokenize("Café naïve"), ["caf", "na", "ve"]);
  assert.deepEqual(tokenize("नमस्ते दुनिया"), []);
  assert.equal(normalizeText("HeLLo"), "hello");
});

test("extractFeatures matches every golden vector exactly as float32", () => {
  for (const goldenCase of golden.cases) {
    const features = extractFeatures(goldenCase.text);
    assert.ok(features instanceof Float32Array, `${goldenCase.name}: Float32Array`);
    assert.equal(features.length, FEATURE_DIM, `${goldenCase.name}: length`);

    const expected = new Float32Array(FEATURE_DIM);
    for (const [index, value] of goldenCase.nonzero) {
      assert.ok(index >= 0 && index < FEATURE_DIM);
      expected[index] = Math.fround(value);
    }
    let nonzero = 0;
    for (let i = 0; i < FEATURE_DIM; i++) {
      assert.ok(
        Object.is(features[i], expected[i]),
        `${goldenCase.name}: mismatch at index ${i}: ${features[i]} !== ${expected[i]}`
      );
      if (features[i] !== 0) {
        assert.ok(Number.isFinite(features[i]), `${goldenCase.name}: non-finite`);
        nonzero++;
      }
    }
    assert.equal(nonzero, goldenCase.nonzero_count, `${goldenCase.name}: nonzero count`);
    assert.equal(
      sha256Float32Le(features),
      goldenCase.sha256_float32_le,
      `${goldenCase.name}: float32 SHA-256`
    );

    // Determinism: a second call returns the same values.
    const again = extractFeatures(goldenCase.text);
    for (let i = 0; i < FEATURE_DIM; i++) {
      assert.ok(Object.is(features[i], again[i]), `${goldenCase.name}: nondeterministic`);
    }

    // L2 norm is 1 for non-zero vectors and the zero vector stays zero.
    let squared = 0.0;
    for (let i = 0; i < FEATURE_DIM; i++) squared += features[i] * features[i];
    if (goldenCase.nonzero_count === 0) {
      assert.equal(squared, 0);
    } else {
      assert.ok(Math.abs(squared - 1.0) < 1e-5, `${goldenCase.name}: norm ${squared}`);
    }
  }
});

test("empty, punctuation-only and non-Latin inputs produce the zero vector", () => {
  for (const name of ["empty", "whitespace_only", "punctuation_only", "non_latin_scripts"]) {
    const goldenCase = golden.cases.find((item) => item.name === name);
    assert.ok(goldenCase, name);
    assert.equal(goldenCase.nonzero_count, 0);
    const features = extractFeatures(goldenCase.text);
    assert.ok(features.every((value) => value === 0 && Object.is(value, 0)));
  }
});

test("hash collision case is same-bucket and same-sign as the v1 formula requires", () => {
  const collision = golden.hash_collision;
  assert.equal(collision.same_bucket, true);
  assert.equal(collision.opposite_sign_collision_possible, false);
  assert.equal(collision.hashes.length, 2);
  assert.equal(collision.tokens.length, 2);
  const [h1, h2] = collision.hashes;
  assert.equal(h1 & 0x7ff, collision.bucket);
  assert.equal(h2 & 0x7ff, collision.bucket);
  const sign = (h: number): number => ((h & 1) === 0 ? 1 : -1);
  assert.equal(sign(h1), collision.signs[0]);
  assert.equal(sign(h2), collision.signs[1]);
  assert.equal(collision.signs[0], collision.signs[1]);

  // Both colliding keys contribute to the same bucket in isolation.
  const singleA = extractFeatures(collision.tokens[0]);
  const singleB = extractFeatures(collision.tokens[1]);
  assert.notEqual(singleA[collision.bucket], 0);
  assert.notEqual(singleB[collision.bucket], 0);
  assert.equal(Math.sign(singleA[collision.bucket]), Math.sign(singleB[collision.bucket]));

  // Because the sign is a function of bit 0, which is part of the bucket,
  // opposite-sign collisions within one bucket cannot exist in v1.
  for (let i = 0; i < 2000; i++) {
    const h = hashKey("w1:t" + i);
    const bucket = h & 0x7ff;
    const expectedSign = bucket % 2 === 0 ? 1 : -1;
    assert.equal((h & 1) === 0 ? 1 : -1, expectedSign);
  }
});

test("extractFeatures rejects non-string input", () => {
  for (const value of [null, undefined, 123, {}, ["a"]]) {
    assert.throws(() => extractFeatures(value as unknown as string), TypeError);
  }
});
