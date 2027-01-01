/**
 * Isolated Python/JavaScript/TensorFlow.js inference compatibility tests.
 *
 * This uses the actual TypeScript feature extractor and the canonical JSON
 * bundle schema, plus a real TensorFlow.js Dense(1, sigmoid) model with
 * kernel shape [2048, 1] and bias shape [1].  It is an isolated compatibility
 * test: no Chrome extension code exists in this repository yet, so full
 * extension integration is NOT tested here.
 *
 * The bundle is a deterministic SYNTHETIC weight vector for serialization and
 * parity testing only; it is not a trained model.
 */
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import * as tf from "@tensorflow/tfjs";

import { extractFeatures, FEATURE_DIM } from "../features.ts";
import {
  validateBundle,
  predictProbability,
  classifyProbability,
  FEATURE_SPEC_VERSION,
  FORMAT,
  FORMAT_VERSION,
  MODEL_TYPE,
} from "../inference.ts";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const GOLDEN_PATH = path.resolve(HERE, "../../tests/golden/inference_golden_vectors.json");
const BUNDLE_PATH = path.resolve(HERE, "../../tests/golden/synthetic_test_bundle.json");

interface InferenceCase {
  name: string;
  text: string;
  expected_probability: number;
  expected_label: number;
}

interface InferenceGolden {
  schema: string;
  note: string;
  threshold: number;
  cases: InferenceCase[];
}

const golden = JSON.parse(readFileSync(GOLDEN_PATH, "utf8")) as InferenceGolden;
const rawBundle = JSON.parse(readFileSync(BUNDLE_PATH, "utf8")) as unknown;
const bundle = validateBundle(rawBundle);
const TOLERANCE = 1e-5;

function cloneBundle(): Record<string, any> {
  return JSON.parse(readFileSync(BUNDLE_PATH, "utf8")) as Record<string, any>;
}

function buildTfjsModel(validated: typeof bundle): tf.Sequential {
  const model = tf.sequential();
  model.add(
    tf.layers.dense({
      units: 1,
      activation: "sigmoid",
      useBias: true,
      inputShape: [FEATURE_DIM],
    })
  );
  const kernel = tf.tensor2d(validated.weights.kernel, [FEATURE_DIM, 1], "float32");
  const bias = tf.tensor1d([validated.weights.bias], "float32");
  model.layers[0].setWeights([kernel, bias]);
  kernel.dispose();
  bias.dispose();
  return model;
}

async function tfjsProbability(model: tf.Sequential, features: Float32Array): Promise<number> {
  const input = tf.tensor2d(features, [1, FEATURE_DIM], "float32");
  const output = model.predict(input) as tf.Tensor;
  const data = await output.data();
  input.dispose();
  output.dispose();
  return data[0];
}

test("golden synthetic bundle validates and preserves canonical fields", () => {
  assert.equal(bundle.format, FORMAT);
  assert.equal(bundle.format, "hoaxprotekt.linear-model");
  assert.equal(bundle.format_version, 1);
  assert.equal(bundle.model_type, "logistic_regression");
  assert.equal(bundle.feature_spec_version, "hoaxprotekt-hash-v1");
  assert.equal(bundle.feature_spec_version, FEATURE_SPEC_VERSION);
  assert.equal(bundle.feature_dim, 2048);
  assert.equal(bundle.dtype, "float32");
  assert.equal(bundle.weights.kernel.length, 2048);
  assert.equal(typeof bundle.weights.bias, "number");
  assert.equal(bundle.threshold, golden.threshold);
  assert.equal(golden.note.toLowerCase().includes("synthetic"), true);
  assert.equal(bundle.metadata.created_by, "training");
  assert.equal(bundle.metadata.round, 0);
  const keys = Object.keys(rawBundle as Record<string, unknown>);
  assert.deepEqual(keys, [
    "format",
    "format_version",
    "model_type",
    "feature_spec_version",
    "feature_dim",
    "dtype",
    "threshold",
    "weights",
    "metadata",
  ]);
  assert.deepEqual(Object.keys((rawBundle as any).weights), ["kernel", "bias"]);
  assert.equal("model_version" in (rawBundle as Record<string, unknown>), false);
});

test("TensorFlow.js model has the agreed architecture and weights", async () => {
  const model = buildTfjsModel(bundle);
  try {
    assert.equal(model.layers.length, 1);
    assert.equal(model.countParams(), 2049);
    const weights = model.layers[0].getWeights();
    assert.equal(weights.length, 2);
    assert.deepEqual(weights[0].shape, [2048, 1]);
    assert.deepEqual(weights[1].shape, [1]);
    const [kernelData, biasData] = await Promise.all([
      weights[0].data(),
      weights[1].data(),
    ]);
    assert.equal(kernelData.length, 2048);
    assert.equal(biasData.length, 1);
    for (const index of [0, 1, 2, 1023, 1024, 2047]) {
      assert.equal(
        kernelData[index],
        Math.fround(bundle.weights.kernel[index]),
        `kernel round-trip index ${index}`
      );
    }
    assert.ok(Math.abs(biasData[0] - Math.fround(bundle.weights.bias)) < 1e-12);
  } finally {
    model.dispose();
  }
});

test("Python golden, pure JS and TensorFlow.js probabilities agree within 1e-5", async () => {
  const model = buildTfjsModel(bundle);
  let positives = 0;
  let negatives = 0;
  try {
    for (const testCase of golden.cases) {
      const features = extractFeatures(testCase.text);
      const jsProbability = predictProbability(features, bundle);
      const tfProbability = await tfjsProbability(model, features);

      assert.ok(
        Number.isFinite(jsProbability) && jsProbability >= 0 && jsProbability <= 1,
        `${testCase.name}: JS probability range`
      );
      assert.ok(
        Number.isFinite(tfProbability) && tfProbability >= 0 && tfProbability <= 1,
        `${testCase.name}: TF.js probability range`
      );
      assert.ok(
        Math.abs(jsProbability - testCase.expected_probability) <= TOLERANCE,
        `${testCase.name}: JS ${jsProbability} vs Python ${testCase.expected_probability}`
      );
      assert.ok(
        Math.abs(tfProbability - testCase.expected_probability) <= TOLERANCE,
        `${testCase.name}: TF.js ${tfProbability} vs Python ${testCase.expected_probability}`
      );
      assert.ok(
        Math.abs(tfProbability - jsProbability) <= TOLERANCE,
        `${testCase.name}: TF.js ${tfProbability} vs JS ${jsProbability}`
      );

      const jsLabel = classifyProbability(jsProbability, bundle.threshold);
      const tfLabel = classifyProbability(tfProbability, bundle.threshold);
      assert.equal(jsLabel, testCase.expected_label, `${testCase.name}: JS label`);
      assert.equal(tfLabel, testCase.expected_label, `${testCase.name}: TF.js label`);
      assert.equal(jsLabel, tfLabel, `${testCase.name}: label consistency`);
      if (jsLabel === 1) positives++;
      else negatives++;
    }
  } finally {
    model.dispose();
  }
  // The synthetic weights exercise both sides of the frozen threshold.
  assert.ok(positives > 0 && negatives > 0, `both classes should occur (${positives}/${negatives})`);
});

test("threshold rule is p >= threshold and threshold is inclusive", () => {
  assert.equal(classifyProbability(0.535, 0.535), 1);
  assert.equal(classifyProbability(0.5349999, 0.535), 0);
  assert.equal(classifyProbability(0, 0.5), 0);
  assert.equal(classifyProbability(1, 0.5), 1);
  assert.equal(classifyProbability(0.5, 0.5), 1);
  assert.throws(() => classifyProbability(Number.NaN, 0.5));
  assert.throws(() => classifyProbability(0.5, 0));
  assert.throws(() => classifyProbability(0.5, 1));
});

test("features must be a Float32Array of exactly 2048 finite values", () => {
  const valid = extractFeatures("apply now");
  assert.equal(valid.length, 2048);
  assert.throws(() => predictProbability(valid.slice(0, 2047), bundle), /2048/);
  assert.throws(
    () => predictProbability(Array.from(valid) as unknown as Float32Array, bundle),
    /Float32Array/
  );
  const bad = new Float32Array(valid);
  bad[7] = Number.NaN;
  assert.throws(() => predictProbability(bad, bundle), /finite/);
  const infinite = new Float32Array(valid);
  infinite[7] = Number.POSITIVE_INFINITY;
  assert.throws(() => predictProbability(infinite, bundle), /finite/);
});

test("malformed bundles are rejected and never silently repaired", () => {
  const mutations: [string, (draft: Record<string, any>) => void, RegExp][] = [
    ["wrong format", (d) => { d.format = "other"; }, /format/],
    ["wrong format_version", (d) => { d.format_version = 2; }, /format_version/],
    ["string format_version", (d) => { d.format_version = "1"; }, /format_version/],
    ["wrong model_type", (d) => { d.model_type = "mlp"; }, /model_type/],
    ["wrong feature_spec_version", (d) => { d.feature_spec_version = "hoaxprotekt-hash-v2"; }, /feature_spec_version/],
    ["wrong feature_dim", (d) => { d.feature_dim = 1024; }, /feature_dim/],
    ["wrong dtype", (d) => { d.dtype = "float64"; }, /dtype/],
    ["missing threshold", (d) => { delete d.threshold; }, /missing required field/i],
    ["missing format", (d) => { delete d.format; }, /missing required field/i],
    ["missing feature_dim", (d) => { delete d.feature_dim; }, /missing required field/i],
    ["threshold zero", (d) => { d.threshold = 0; }, /threshold/],
    ["threshold one", (d) => { d.threshold = 1; }, /threshold/],
    ["threshold string", (d) => { d.threshold = "0.5"; }, /threshold/],
    ["NaN threshold", (d) => { d.threshold = Number.NaN; }, /threshold/],
    ["missing weights", (d) => { delete d.weights; }, /missing required field/i],
    ["missing bias", (d) => { delete d.weights.bias; }, /bias/],
    ["kernel too short", (d) => { d.weights.kernel = d.weights.kernel.slice(0, 2047); }, /length 2048/],
    ["kernel too long", (d) => { d.weights.kernel.push(0); }, /length 2048/],
    ["kernel not array", (d) => { d.weights.kernel = "0,0,0"; }, /array/],
    ["NaN kernel value", (d) => { d.weights.kernel[100] = Number.NaN; }, /finite/],
    ["Infinity kernel value", (d) => { d.weights.kernel[100] = Number.POSITIVE_INFINITY; }, /finite/],
    ["string kernel value", (d) => { d.weights.kernel[100] = "0.5"; }, /finite/],
    ["null kernel value", (d) => { d.weights.kernel[100] = null; }, /finite/],
    ["NaN bias", (d) => { d.weights.bias = Number.NaN; }, /bias/],
    ["Infinity bias", (d) => { d.weights.bias = Number.POSITIVE_INFINITY; }, /bias/],
    ["string bias", (d) => { d.weights.bias = "0.1"; }, /bias/],
    ["missing metadata", (d) => { delete d.metadata; }, /missing required field/i],
    ["bad metadata round", (d) => { d.metadata.round = -1; }, /round/],
    ["bad created_by", (d) => { d.metadata.created_by = "unknown"; }, /created_by/],
    ["unknown top-level field", (d) => { d.model_version = 1; }, /unknown top-level/i],
    ["unknown weights field", (d) => { d.weights.extra = 1; }, /unknown.*field/i],
    ["array instead of object", (d) => { for (const key of Object.keys(d)) delete d[key]; d.push?.(1); }, /object/],
  ];
  for (const [name, mutate, pattern] of mutations) {
    let draft: any;
    if (name === "array instead of object") {
      draft = [];
    } else {
      draft = cloneBundle();
      mutate(draft);
    }
    assert.throws(() => validateBundle(draft), pattern, name);
  }
});
