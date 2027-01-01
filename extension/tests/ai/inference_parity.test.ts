/**
 * Parity tests using Member 1's shared golden vectors and synthetic test bundle.
 *
 * IMPORTANT: synthetic_test_bundle.json contains SYNTHETIC weights strictly for
 * serialization and numerical parity verification — NOT real-world accuracy or
 * Round 0 trained model verification.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { extractFeatures } from '../../src/ai/features.ts';
import {
  validateBundle,
  predictProbability,
  classifyProbability,
  FEATURE_SPEC_VERSION,
  FORMAT,
} from '../../src/ai/inference.ts';
import {
  buildTfjsModel,
  ensureTfjsBackend,
  predictWithTfjs,
} from '../../src/ai/tfjsRuntime.ts';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const GOLDEN_PATH = path.resolve(
  HERE,
  '../golden/inference_golden_vectors.json',
);
const BUNDLE_PATH = path.resolve(HERE, '../golden/synthetic_test_bundle.json');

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

const golden = JSON.parse(readFileSync(GOLDEN_PATH, 'utf8')) as InferenceGolden;
const rawBundle = JSON.parse(readFileSync(BUNDLE_PATH, 'utf8')) as unknown;
const bundle = validateBundle(rawBundle);
const TOLERANCE = 1e-5;

function cloneBundle(): Record<string, unknown> {
  return JSON.parse(readFileSync(BUNDLE_PATH, 'utf8')) as Record<string, unknown>;
}

test('Member 1 synthetic parity bundle validates and preserves canonical fields', () => {
  assert.equal(bundle.format, FORMAT);
  assert.equal(bundle.format, 'hoaxprotekt.linear-model');
  assert.equal(bundle.format_version, 1);
  assert.equal(bundle.model_type, 'logistic_regression');
  assert.equal(bundle.feature_spec_version, 'hoaxprotekt-hash-v1');
  assert.equal(bundle.feature_spec_version, FEATURE_SPEC_VERSION);
  assert.equal(bundle.feature_dim, 2048);
  assert.equal(bundle.dtype, 'float32');
  assert.equal(bundle.weights.kernel.length, 2048);
  assert.equal(typeof bundle.weights.bias, 'number');
  assert.equal(bundle.threshold, golden.threshold);
  assert.equal(golden.note.toLowerCase().includes('synthetic'), true);
  assert.equal(bundle.metadata.created_by, 'training');
  assert.equal(bundle.metadata.round, 0);
});

test('TensorFlow.js model matches agreed architecture (Dense("logit", 1, sigmoid), 2049 params)', async () => {
  await ensureTfjsBackend();
  const model = buildTfjsModel(bundle);
  try {
    assert.equal(model.layers.length, 1);
    assert.equal(model.layers[0].name, 'logit');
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
        `kernel round-trip index ${index}`,
      );
    }
    assert.ok(Math.abs(biasData[0] - Math.fround(bundle.weights.bias)) < 1e-12);
  } finally {
    model.dispose();
  }
});

test('Python golden, pure JS, and TensorFlow.js probabilities & classifications agree within 1e-5', async () => {
  await ensureTfjsBackend();
  const model = buildTfjsModel(bundle);
  let positives = 0;
  let negatives = 0;
  let maxJsDiff = 0;
  let maxTfDiff = 0;
  let maxTfJsDiff = 0;

  try {
    for (const testCase of golden.cases) {
      const features = extractFeatures(testCase.text);
      const jsProbability = predictProbability(features, bundle);
      const tfProbability = await predictWithTfjs(model, features);

      const jsDiff = Math.abs(jsProbability - testCase.expected_probability);
      const tfDiff = Math.abs(tfProbability - testCase.expected_probability);
      const tfJsDiff = Math.abs(tfProbability - jsProbability);
      maxJsDiff = Math.max(maxJsDiff, jsDiff);
      maxTfDiff = Math.max(maxTfDiff, tfDiff);
      maxTfJsDiff = Math.max(maxTfJsDiff, tfJsDiff);

      assert.ok(
        jsDiff <= TOLERANCE,
        `${testCase.name}: JS ${jsProbability} vs Python ${testCase.expected_probability} (diff ${jsDiff})`,
      );
      assert.ok(
        tfDiff <= TOLERANCE,
        `${testCase.name}: TF.js ${tfProbability} vs Python ${testCase.expected_probability} (diff ${tfDiff})`,
      );
      assert.ok(
        tfJsDiff <= TOLERANCE,
        `${testCase.name}: TF.js ${tfProbability} vs JS ${jsProbability} (diff ${tfJsDiff})`,
      );

      const jsLabel = classifyProbability(jsProbability, bundle.threshold);
      const tfLabel = classifyProbability(tfProbability, bundle.threshold);
      assert.equal(jsLabel, testCase.expected_label, `${testCase.name}: JS label`);
      assert.equal(tfLabel, testCase.expected_label, `${testCase.name}: TF.js label`);
      assert.equal(jsLabel, tfLabel, `${testCase.name}: label consistency`);
      if (jsLabel === 1) positives += 1;
      else negatives += 1;
    }
  } finally {
    model.dispose();
  }

  console.log('[Parity summary — synthetic golden bundle]', {
    cases: golden.cases.length,
    threshold: bundle.threshold,
    tolerance: TOLERANCE,
    maxJsVsPythonDiff: maxJsDiff,
    maxTfjsVsPythonDiff: maxTfDiff,
    maxTfjsVsJsDiff: maxTfJsDiff,
    positives,
    negatives,
  });

  assert.ok(
    positives > 0 && negatives > 0,
    `both classes should occur (${positives}/${negatives})`,
  );
});

test('malformed bundles are rejected and never silently repaired', () => {
  const mutations: [string, (draft: Record<string, unknown>) => void, RegExp][] = [
    ['wrong format', (d) => { d.format = 'other'; }, /format/],
    ['wrong format_version', (d) => { d.format_version = 2; }, /format_version/],
    ['string format_version', (d) => { d.format_version = '1'; }, /format_version/],
    ['wrong model_type', (d) => { d.model_type = 'mlp'; }, /model_type/],
    ['wrong feature_spec_version', (d) => { d.feature_spec_version = 'hoaxprotekt-hash-v2'; }, /feature_spec_version/],
    ['wrong feature_dim', (d) => { d.feature_dim = 1024; }, /feature_dim/],
    ['wrong dtype', (d) => { d.dtype = 'float64'; }, /dtype/],
    ['missing threshold', (d) => { delete d.threshold; }, /missing required field/i],
    ['threshold zero', (d) => { d.threshold = 0; }, /threshold/],
    ['threshold one', (d) => { d.threshold = 1; }, /threshold/],
    ['NaN threshold', (d) => { d.threshold = Number.NaN; }, /threshold/],
    ['missing weights', (d) => { delete d.weights; }, /missing required field/i],
    ['kernel too short', (d) => { (d.weights as Record<string, unknown[]>).kernel = (d.weights as Record<string, unknown[]>).kernel.slice(0, 2047); }, /length 2048/],
    ['NaN kernel value', (d) => { (d.weights as Record<string, unknown[]>).kernel[100] = Number.NaN; }, /finite/],
    ['Infinity bias', (d) => { (d.weights as Record<string, unknown>).bias = Number.POSITIVE_INFINITY; }, /bias/],
    ['missing metadata', (d) => { delete d.metadata; }, /missing required field/i],
    ['bad metadata round', (d) => { (d.metadata as Record<string, unknown>).round = -1; }, /round/],
    ['bad created_by', (d) => { (d.metadata as Record<string, unknown>).created_by = 'unknown'; }, /created_by/],
    ['unknown top-level field', (d) => { d.model_version = 1; }, /unknown top-level/i],
    ['unknown weights field', (d) => { (d.weights as Record<string, unknown>).extra = 1; }, /unknown.*field/i],
  ];

  for (const [name, mutate, pattern] of mutations) {
    const draft = cloneBundle();
    mutate(draft);
    assert.throws(() => validateBundle(draft), pattern, name);
  }
  assert.throws(() => validateBundle([]), /object/);
});
