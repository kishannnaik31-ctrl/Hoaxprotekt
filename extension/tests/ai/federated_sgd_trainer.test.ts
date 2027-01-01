import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  FEDERATED_SGD_CONFIG,
  PAYLOAD_HASH_CANONICALIZATION,
  trainFederatedSgd,
  trainFederatedSgdFromFeatures,
  type LabelledTrainingExample,
} from '../../src/ai/training/federatedSgdTrainer.ts';
import type { TrainingParityFixture } from '../../src/ai/training/trainer.ts';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PARITY_DIR = path.resolve(
  HERE,
  '../../../ai-engine/artifacts/phase4/training_parity',
);

const fixture = JSON.parse(
  readFileSync(path.join(PARITY_DIR, 'training_parity_fixture.json'), 'utf8'),
) as TrainingParityFixture;
const round0Bundle = JSON.parse(
  readFileSync(path.join(PARITY_DIR, 'round0_model_bundle.json'), 'utf8'),
) as Record<string, unknown>;

function makeExamples(count: number): LabelledTrainingExample[] {
  return Array.from({ length: count }, (_, i) => ({
    text:
      i % 2 === 0
        ? `Regular campus seminar update number ${i} library schedule`
        : `Urgent internship fee number ${i} pay deposit now guaranteed job`,
    label: (i % 2 === 0 ? 0 : 1) as 0 | 1,
  }));
}

test('federated SGD trainer matches E3 Python/Keras reference within 1e-5', async () => {
  const originalSnapshot = JSON.stringify(round0Bundle);
  const result = await trainFederatedSgdFromFeatures(
    round0Bundle,
    fixture.dataset.features,
    fixture.dataset.labels,
    {
      clientId: 'client-1',
      permutation: fixture.training_config.batch_ordering.flat_permutation,
    },
  );

  // Starting Round 0 bundle must never be mutated.
  assert.equal(JSON.stringify(round0Bundle), originalSnapshot);

  // Confirm exact batch sizes including final partial batch of 2.
  assert.deepEqual(result.batchSizes, [16, 16, 16, 2]);
  assert.equal(result.numExamples, 50);
  assert.equal(result.payload.num_examples, 50);

  let maxKernelDiff = 0;
  let sqSum = 0;
  for (let i = 0; i < 2048; i += 1) {
    const d =
      result.payload.weights.kernel[i] -
      fixture.expected.final_weights.kernel[i];
    maxKernelDiff = Math.max(maxKernelDiff, Math.abs(d));
    sqSum += d * d;
  }
  const kernelL2Diff = Math.sqrt(sqSum);
  const biasDiff = Math.abs(
    result.payload.weights.bias - fixture.expected.final_weights.bias,
  );
  const initialLossDiff = Math.abs(
    result.initialWeightedLoss - fixture.expected.initial_weighted_loss,
  );
  const finalLossDiff = Math.abs(
    result.finalWeightedLoss - fixture.expected.final_weighted_loss,
  );
  const fitLossDiff = Math.abs(
    result.fitEpochWeightedLoss - fixture.expected.fit_epoch_weighted_loss,
  );
  const tol = fixture.parity_tolerance.recommended_max_abs_diff;

  console.log('[Federated SGD E3 parity]', {
    backend: result.backend,
    maxKernelDiff,
    kernelL2Diff,
    biasDiff,
    initialLossDiff,
    finalLossDiff,
    fitLossDiff,
    tolerance: tol,
    payloadSha256: result.payloadSha256,
  });

  assert.ok(maxKernelDiff <= tol);
  assert.ok(kernelL2Diff <= tol);
  assert.ok(biasDiff <= tol);
  assert.ok(initialLossDiff <= tol);
  assert.ok(finalLossDiff <= tol);
  assert.ok(fitLossDiff <= tol);
  assert.ok(result.finalWeightedLoss < result.initialWeightedLoss);

  // Verify deterministic SHA-256 matches independent node:crypto computation.
  const expectedSha = createHash('sha256')
    .update(JSON.stringify(result.payload))
    .digest('hex');
  assert.equal(result.payloadSha256, expectedSha);
  assert.equal(result.hashCanonicalization, PAYLOAD_HASH_CANONICALIZATION);
});

test('enforces 50-1000 labelled example-count policy (rejects 49 and 1001, accepts 50 and 1000)', async () => {
  assert.equal(FEDERATED_SGD_CONFIG.minExamples, 50);
  assert.equal(FEDERATED_SGD_CONFIG.maxExamples, 1000);

  await assert.rejects(
    () =>
      trainFederatedSgd(round0Bundle, makeExamples(49), {
        clientId: 'client-1',
      }),
    /50 and 1000/i,
  );

  await assert.rejects(
    () =>
      trainFederatedSgd(round0Bundle, makeExamples(1001), {
        clientId: 'client-1',
      }),
    /50 and 1000/i,
  );

  const res50 = await trainFederatedSgd(round0Bundle, makeExamples(50), {
    clientId: 'client-1',
  });
  assert.equal(res50.numExamples, 50);
  assert.equal(res50.payload.num_examples, 50);
  assert.deepEqual(res50.batchSizes, [16, 16, 16, 2]);
  assert.deepEqual(Object.keys(res50.payload).sort(), [
    'client_id',
    'feature_spec_version',
    'format_version',
    'model_id',
    'num_examples',
    'round',
    'weights',
  ]);
  assert.equal(res50.payload.format_version, 1);
  assert.equal(res50.payload.round, 0);
  assert.equal(res50.payload.model_id, 'hoaxprotekt-logreg-v1');
  assert.equal(res50.payload.feature_spec_version, 'hoaxprotekt-hash-v1');
  assert.equal(res50.payload.weights.kernel.length, 2048);

  // Confirm raw messages, labels, and feature vectors are excluded.
  const serialized = JSON.stringify(res50.payload);
  assert.equal(serialized.includes('campus seminar'), false);
  assert.equal(serialized.includes('internship fee'), false);
  assert.equal('messages' in res50.payload, false);
  assert.equal('labels' in res50.payload, false);
  assert.equal('features' in res50.payload, false);

  // Determinism: identical call produces identical SHA-256.
  const res50Again = await trainFederatedSgd(round0Bundle, makeExamples(50), {
    clientId: 'client-1',
  });
  assert.equal(res50Again.payloadSha256, res50.payloadSha256);

  // Upper bound: 1000 examples accepted, final partial batch of 8 kept.
  const res1000 = await trainFederatedSgd(round0Bundle, makeExamples(1000), {
    clientId: 'client-1',
  });
  assert.equal(res1000.numExamples, 1000);
  assert.equal(res1000.payload.num_examples, 1000);
  assert.equal(res1000.batchSizes.length, 63);
  assert.equal(res1000.batchSizes[62], 8);
  assert.equal(
    res1000.batchSizes.reduce((acc, s) => acc + s, 0),
    1000,
  );
});
