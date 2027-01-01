import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  trainLocalCandidate,
  type VerifiedTrainingExample,
} from '../../src/ai/training/localTrainer.ts';
import { validateBundle } from '../../src/ai/inference.ts';
import {
  buildFederatedUpdatePayload,
  FEDERATED_CONTRACT,
} from '../../src/api/index.ts';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BUNDLE_PATH = path.resolve(HERE, '../golden/synthetic_test_bundle.json');

const activeBundle = JSON.parse(
  readFileSync(BUNDLE_PATH, 'utf8'),
) as Record<string, unknown>;

function makeExamples(): VerifiedTrainingExample[] {
  const examples: VerifiedTrainingExample[] = [];

  for (let i = 0; i < 10; i++) {
    examples.push({
      text: `Safe university announcement number ${i} regular semester information`,
      label: 0,
      verified: true,
    });

    examples.push({
      text: `Scam internship number ${i} pay registration fee urgently claim guaranteed job`,
      label: 1,
      verified: true,
    });
  }

  return examples;
}

test('local trainer rejects unverified examples', async () => {
  const examples = makeExamples();

  examples[0] = {
    ...examples[0],
    verified: false,
  } as VerifiedTrainingExample;

  await assert.rejects(
    () => trainLocalCandidate(activeBundle, examples),
    /unverified/i,
  );
});

test('local trainer rejects duplicate examples', async () => {
  const examples = makeExamples();
  examples[1] = { ...examples[0], label: 1 };

  await assert.rejects(
    () => trainLocalCandidate(activeBundle, examples),
    /duplicate/i,
  );
});

test('local trainer requires enough examples from both classes', async () => {
  const examples = makeExamples().filter(example => example.label === 0);

  await assert.rejects(
    () => trainLocalCandidate(activeBundle, examples),
    /at least 10 verified examples per class/i,
  );
});

test('local training produces a separate validated candidate', async () => {
  const originalBundle = JSON.stringify(activeBundle);

  const result = await trainLocalCandidate(activeBundle, makeExamples());

  assert.equal(JSON.stringify(activeBundle), originalBundle);

  const candidate = validateBundle(result.candidate);

  assert.equal(candidate.format, 'hoaxprotekt.linear-model');
  assert.equal(candidate.feature_spec_version, 'hoaxprotekt-hash-v1');
  assert.equal(candidate.threshold, activeBundle.threshold);
  assert.equal(candidate.metadata.created_by, 'training');
  assert.equal(candidate.metadata.round, 0);

  assert.equal(
    result.trainingExamples + result.validationExamples,
    20,
  );

  assert.equal(result.validation.examples, result.validationExamples);
  assert.ok(Number.isFinite(result.validation.loss));
  assert.ok(Number.isFinite(result.baseline.loss));
  assert.equal(typeof result.recommended, 'boolean');
  assert.ok(result.reason.length > 0);

  assert.equal('text' in result, false);
  assert.equal('examples' in result, false);
});

test('local training output converts to a valid federated update payload with no raw text or labels', async () => {
  const examples = makeExamples();
  const result = await trainLocalCandidate(activeBundle, examples);

  // Local unit fixture uses 20 examples for fast training; federated submissions require 50-1000.
  assert.throws(
    () =>
      buildFederatedUpdatePayload(result.candidate, {
        clientId: 'client_pseudo_local_01',
        numExamples: result.trainingExamples,
      }),
    /50 and 1000/i,
  );

  const payload = buildFederatedUpdatePayload(result.candidate, {
    clientId: 'client_pseudo_local_01',
    numExamples: 50,
  });

  assert.deepEqual(Object.keys(payload).sort(), [
    'client_id',
    'feature_spec_version',
    'format_version',
    'model_id',
    'num_examples',
    'round',
    'weights',
  ]);
  assert.equal(payload.format_version, FEDERATED_CONTRACT.FORMAT_VERSION);
  assert.equal(payload.model_id, 'hoaxprotekt-logreg-v1');
  assert.equal(payload.feature_spec_version, 'hoaxprotekt-hash-v1');
  assert.equal(payload.num_examples, 50);
  assert.ok(payload.num_examples >= 50 && payload.num_examples <= 1000);
  assert.equal(payload.weights.kernel.length, 2048);
  assert.ok(
    payload.weights.kernel.every(
      (v) => Number.isFinite(v) && v >= -100 && v <= 100,
    ),
  );
  assert.ok(
    Number.isFinite(payload.weights.bias) &&
      payload.weights.bias >= -100 &&
      payload.weights.bias <= 100,
  );

  const serialized = JSON.stringify(payload);
  assert.equal(serialized.includes('university announcement'), false);
  assert.equal(serialized.includes('registration fee'), false);
  assert.equal('labels' in payload, false);
  assert.equal('messages' in payload, false);
  assert.equal('features' in payload, false);
});
