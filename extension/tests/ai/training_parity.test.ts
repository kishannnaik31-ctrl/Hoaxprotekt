import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  trainParityFixture,
  type TrainingParityFixture,
} from '../../src/ai/training/trainer.ts';

const HERE = path.dirname(fileURLToPath(import.meta.url));

const FIXTURE_PATH = path.resolve(
  HERE,
  '../../../ai-engine/artifacts/phase4/training_parity/training_parity_fixture.json',
);

const fixture = JSON.parse(
  readFileSync(FIXTURE_PATH, 'utf8'),
) as TrainingParityFixture;

test('E3 TensorFlow.js training matches Python/Keras reference', async () => {
  const result = await trainParityFixture(fixture);

  console.log('[E3 training parity]', {
    initialWeightedLoss: result.initialWeightedLoss,
    expectedInitialLoss: fixture.expected.initial_weighted_loss,
    finalWeightedLoss: result.finalWeightedLoss,
    expectedFinalLoss: fixture.expected.final_weighted_loss,
    fitEpochWeightedLoss: result.fitEpochWeightedLoss,
    expectedFitLoss: fixture.expected.fit_epoch_weighted_loss,
    maxKernelDifference: result.maxKernelDifference,
    biasDifference: result.biasDifference,
    initialLossDifference: result.initialLossDifference,
    finalLossDifference: result.finalLossDifference,
    fitLossDifference: result.fitLossDifference,
  });

  assert.equal(result.passed, true, 'E3 training parity failed');
});
