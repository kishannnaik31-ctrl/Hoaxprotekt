/**
 * Dedicated Federated SGD local training path (Phase 4).
 *
 * Implements the team-frozen SGD configuration for Round 0 federated updates:
 *   - Model ID: hoaxprotekt-logreg-v1
 *   - Feature spec: hoaxprotekt-hash-v1 (2048 dims, float32)
 *   - Optimizer: SGD, lr = 0.01, epochs = 1, batch_size = 16, drop_remainder = false
 *   - Class weights: Safe (0) = 0.5295873689797002, Scam (1) = 8.949551569506726
 *   - Client-side example count: 50 to 1000 labelled examples inclusive
 *
 * Kept strictly separate from:
 *   - Frozen E3 parity harness (`src/ai/training/trainer.ts`)
 *   - Adam-based local candidate trainer (`src/ai/training/localTrainer.ts`)
 */
import * as tf from '@tensorflow/tfjs';
import {
  buildFederatedUpdatePayload,
  type FederatedUpdatePayload,
} from '../../api/client.ts';
import { FEATURE_DIM, FEATURE_SPEC_VERSION, extractFeatures } from '../features.ts';
import { validateBundle, type ModelBundle } from '../inference.ts';
import { buildTfjsModel, ensureTfjsBackend } from '../tfjsRuntime.ts';

export const FEDERATED_SGD_CONFIG = {
  modelId: 'hoaxprotekt-logreg-v1',
  featureSpecVersion: FEATURE_SPEC_VERSION,
  featureDim: FEATURE_DIM,
  optimizer: 'sgd',
  learningRate: 0.01,
  epochs: 1,
  batchSize: 16,
  loss: 'binaryCrossentropy',
  minExamples: 50,
  maxExamples: 1000,
  classWeights: {
    0: 0.5295873689797002,
    1: 8.949551569506726,
  },
} as const;

export const PAYLOAD_HASH_CANONICALIZATION =
  'UTF-8 compact JSON with fixed key order: format_version, round, client_id, model_id, num_examples, feature_spec_version, weights:{kernel,bias}';

export interface LabelledTrainingExample {
  text: string;
  label: 0 | 1;
}

export interface FederatedSgdTrainOptions {
  /** Opaque pseudonymous client ID matching backend pattern. */
  clientId: string;
  /**
   * Optional explicit batch ordering permutation containing [0..n-1] once each.
   * Defaults to deterministic ascending order [0..n-1] when omitted.
   */
  permutation?: readonly number[];
}

export interface FederatedSgdTrainResult {
  payload: FederatedUpdatePayload;
  payloadSha256: string;
  hashCanonicalization: string;
  updatedBundle: ModelBundle;
  numExamples: number;
  initialWeightedLoss: number;
  finalWeightedLoss: number;
  fitEpochWeightedLoss: number;
  batchSizes: number[];
  backend: string;
}

function computeBatchSizes(total: number, batchSize: number): number[] {
  const sizes: number[] = [];
  let remaining = total;
  while (remaining > 0) {
    const take = Math.min(batchSize, remaining);
    sizes.push(take);
    remaining -= take;
  }
  return sizes;
}

function validateExampleCount(count: number): void {
  if (
    !Number.isInteger(count) ||
    count < FEDERATED_SGD_CONFIG.minExamples ||
    count > FEDERATED_SGD_CONFIG.maxExamples
  ) {
    throw new Error(
      `Federated SGD training requires between ${FEDERATED_SGD_CONFIG.minExamples} and ${FEDERATED_SGD_CONFIG.maxExamples} labelled examples (got ${count}).`,
    );
  }
}

function validatePermutation(
  n: number,
  permutation?: readonly number[],
): number[] {
  if (permutation === undefined) {
    return Array.from({ length: n }, (_, i) => i);
  }

  if (permutation.length !== n) {
    throw new Error(
      `Batch permutation length (${permutation.length}) must equal example count (${n}).`,
    );
  }

  const seen = new Set<number>();
  for (const idx of permutation) {
    if (!Number.isInteger(idx) || idx < 0 || idx >= n || seen.has(idx)) {
      throw new Error(
        'Batch permutation must contain every row index exactly once.',
      );
    }
    seen.add(idx);
  }
  return Array.from(permutation);
}

/**
 * Computes a deterministic SHA-256 hex digest of the exact federated payload
 * using fixed snake_case key order and compact UTF-8 JSON (no whitespace).
 */
export async function computePayloadSha256(
  payload: FederatedUpdatePayload,
): Promise<string> {
  const canonicalJson = JSON.stringify({
    format_version: payload.format_version,
    round: payload.round,
    client_id: payload.client_id,
    model_id: payload.model_id,
    num_examples: payload.num_examples,
    feature_spec_version: payload.feature_spec_version,
    weights: {
      kernel: payload.weights.kernel,
      bias: payload.weights.bias,
    },
  });

  const bytes = new TextEncoder().encode(canonicalJson);
  const digestBuffer = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digestBuffer))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}

async function weightedBceFloat64(
  model: tf.Sequential,
  features: tf.Tensor2D,
  labels: readonly number[],
): Promise<number> {
  const output = model.predict(features);
  const prediction = Array.isArray(output) ? output[0] : output;
  try {
    const probabilities = await prediction.data();
    let total = 0;
    for (let i = 0; i < labels.length; i += 1) {
      const p = Math.min(1 - 1e-7, Math.max(1e-7, probabilities[i]));
      const y = labels[i];
      const weight =
        y === 1
          ? FEDERATED_SGD_CONFIG.classWeights[1]
          : FEDERATED_SGD_CONFIG.classWeights[0];
      total += weight * (-y * Math.log(p) - (1 - y) * Math.log(1 - p));
    }
    return total / labels.length;
  } finally {
    prediction.dispose();
  }
}

/**
 * Runs 1 epoch of federated SGD directly on pre-extracted 2048-d feature rows
 * (shared core used by both `trainFederatedSgd` and exact E3 fixture parity tests).
 */
export async function trainFederatedSgdFromFeatures(
  startingBundleInput: unknown,
  featureRows: readonly ArrayLike<number>[],
  labels: readonly number[],
  options: FederatedSgdTrainOptions,
): Promise<FederatedSgdTrainResult> {
  const startingBundle = validateBundle(startingBundleInput);
  if (startingBundle.feature_spec_version !== FEDERATED_SGD_CONFIG.featureSpecVersion) {
    throw new Error(
      `Incompatible feature_spec_version: expected ${FEDERATED_SGD_CONFIG.featureSpecVersion}, got ${startingBundle.feature_spec_version}.`,
    );
  }
  if (startingBundle.feature_dim !== FEDERATED_SGD_CONFIG.featureDim) {
    throw new Error(
      `Incompatible feature_dim: expected ${FEDERATED_SGD_CONFIG.featureDim}, got ${startingBundle.feature_dim}.`,
    );
  }

  if (!Array.isArray(featureRows) || !Array.isArray(labels)) {
    throw new Error('featureRows and labels must be arrays.');
  }

  const n = featureRows.length;
  validateExampleCount(n);

  if (labels.length !== n) {
    throw new Error(
      `Label count (${labels.length}) must match feature row count (${n}).`,
    );
  }

  for (let i = 0; i < n; i += 1) {
    const label = labels[i];
    if (label !== 0 && label !== 1) {
      throw new Error(`Label at index ${i} must be binary (0 or 1).`);
    }
    const row = featureRows[i];
    if (!row || row.length !== FEDERATED_SGD_CONFIG.featureDim) {
      throw new Error(
        `Feature row ${i} must have length ${FEDERATED_SGD_CONFIG.featureDim}.`,
      );
    }
    for (let j = 0; j < FEDERATED_SGD_CONFIG.featureDim; j += 1) {
      if (typeof row[j] !== 'number' || !Number.isFinite(row[j])) {
        throw new Error(`Feature row ${i} contains a non-finite value.`);
      }
    }
  }

  const permutation = validatePermutation(n, options.permutation);
  await ensureTfjsBackend();

  const flatOriginal = new Float32Array(n * FEDERATED_SGD_CONFIG.featureDim);
  const flatOrdered = new Float32Array(n * FEDERATED_SGD_CONFIG.featureDim);
  const orderedLabels = new Float32Array(n);

  for (let i = 0; i < n; i += 1) {
    const src = featureRows[i];
    const baseOffset = i * FEDERATED_SGD_CONFIG.featureDim;
    for (let j = 0; j < FEDERATED_SGD_CONFIG.featureDim; j += 1) {
      flatOriginal[baseOffset + j] = src[j];
    }

    const permIdx = permutation[i];
    const permSrc = featureRows[permIdx];
    for (let j = 0; j < FEDERATED_SGD_CONFIG.featureDim; j += 1) {
      flatOrdered[baseOffset + j] = permSrc[j];
    }
    orderedLabels[i] = labels[permIdx];
  }

  const originalX = tf.tensor2d(
    flatOriginal,
    [n, FEDERATED_SGD_CONFIG.featureDim],
    'float32',
  );
  const trainingX = tf.tensor2d(
    flatOrdered,
    [n, FEDERATED_SGD_CONFIG.featureDim],
    'float32',
  );
  const trainingY = tf.tensor2d(orderedLabels, [n, 1], 'float32');
  const model = buildTfjsModel(startingBundle);

  try {
    model.compile({
      optimizer: tf.train.sgd(FEDERATED_SGD_CONFIG.learningRate),
      loss: FEDERATED_SGD_CONFIG.loss,
    });

    const initialWeightedLoss = await weightedBceFloat64(
      model,
      originalX,
      labels,
    );

    const history = await model.fit(trainingX, trainingY, {
      epochs: FEDERATED_SGD_CONFIG.epochs,
      batchSize: FEDERATED_SGD_CONFIG.batchSize,
      shuffle: false,
      classWeight: {
        0: FEDERATED_SGD_CONFIG.classWeights[0],
        1: FEDERATED_SGD_CONFIG.classWeights[1],
      },
      verbose: 0,
    });

    const fitEpochWeightedLoss = Number(history.history.loss?.[0]);
    if (!Number.isFinite(fitEpochWeightedLoss)) {
      throw new Error('TensorFlow.js did not return a valid epoch loss.');
    }

    const finalWeightedLoss = await weightedBceFloat64(
      model,
      originalX,
      labels,
    );

    const weights = model.layers[0].getWeights();
    const [kernelData, biasData] = await Promise.all([
      weights[0].data(),
      weights[1].data(),
    ]);

    const updatedBundle = validateBundle({
      ...startingBundle,
      weights: {
        kernel: Array.from(kernelData),
        bias: biasData[0],
      },
      metadata: {
        round: startingBundle.metadata.round,
        created_by: 'training',
        notes: `Federated SGD local update (lr=${FEDERATED_SGD_CONFIG.learningRate}, epochs=1, batch_size=16, n=${n})`,
      },
    });

    const payload = buildFederatedUpdatePayload(updatedBundle, {
      clientId: options.clientId,
      numExamples: n,
    });
    const payloadSha256 = await computePayloadSha256(payload);

    return {
      payload,
      payloadSha256,
      hashCanonicalization: PAYLOAD_HASH_CANONICALIZATION,
      updatedBundle,
      numExamples: n,
      initialWeightedLoss,
      finalWeightedLoss,
      fitEpochWeightedLoss,
      batchSizes: computeBatchSizes(n, FEDERATED_SGD_CONFIG.batchSize),
      backend: tf.getBackend(),
    };
  } finally {
    model.dispose();
    originalX.dispose();
    trainingX.dispose();
    trainingY.dispose();
  }
}

/**
 * Extracts `hoaxprotekt-hash-v1` features locally from labelled client text
 * examples and runs the frozen federated SGD training path.
 * Raw messages are never included in the returned payload or hash.
 */
export async function trainFederatedSgd(
  startingBundleInput: unknown,
  examples: readonly LabelledTrainingExample[],
  options: FederatedSgdTrainOptions,
): Promise<FederatedSgdTrainResult> {
  if (!Array.isArray(examples)) {
    throw new Error('Training examples must be an array.');
  }
  validateExampleCount(examples.length);

  const featureRows: Float32Array[] = [];
  const labels: number[] = [];

  for (let i = 0; i < examples.length; i += 1) {
    const example = examples[i];
    if (
      !example ||
      typeof example !== 'object' ||
      typeof example.text !== 'string' ||
      example.text.trim().length === 0 ||
      (example.label !== 0 && example.label !== 1)
    ) {
      throw new Error(`Invalid labelled training example at index ${i}.`);
    }
    featureRows.push(extractFeatures(example.text));
    labels.push(example.label);
  }

  return trainFederatedSgdFromFeatures(
    startingBundleInput,
    featureRows,
    labels,
    options,
  );
}
