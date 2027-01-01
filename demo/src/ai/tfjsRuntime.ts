import * as tf from '@tensorflow/tfjs';
import {
  FEATURE_DIM,
  FEATURE_SPEC_VERSION,
  extractFeatures,
} from './features.ts';
import {
  classifyProbability,
  validateBundle,
  type ModelBundle,
} from './inference.ts';

export type ScanErrorCode =
  | 'EMPTY_SELECTION'
  | 'INVALID_INPUT'
  | 'MODEL_NOT_LOADED'
  | 'INVALID_BUNDLE'
  | 'INFERENCE_FAILED';

export class ScanError extends Error {
  readonly code: ScanErrorCode;

  constructor(code: ScanErrorCode, message: string, cause?: unknown) {
    super(message, cause !== undefined ? { cause } : undefined);
    this.name = 'ScanError';
    this.code = code;
  }
}

export interface ScanInferenceResult {
  probability: number;
  label: 0 | 1;
  threshold: number;
  modelRound: number;
  modelCreatedBy: string;
  featureSpecVersion: string;
  isScreeningSignal: true;
}

let backendReadyPromise: Promise<void> | null = null;

/**
 * Ensures TensorFlow.js is initialized on the CPU backend so inference works
 * consistently in Chrome MV3 service workers (no DOM/WebGL) and Node tests.
 */
export async function ensureTfjsBackend(): Promise<void> {
  if (!backendReadyPromise) {
    backendReadyPromise = (async () => {
      try {
        if (tf.getBackend() !== 'cpu') {
          await tf.setBackend('cpu');
        }
        await tf.ready();
      } catch (err) {
        backendReadyPromise = null;
        throw err;
      }
    })();
  }
  return backendReadyPromise;
}

/**
 * Builds the exact agreed Hoaxprotekt logistic-regression Keras/TF.js model
 * from a validated canonical `hoaxprotekt.linear-model` bundle:
 *   Dense(units=1, activation="sigmoid", useBias=true, name="logit")
 *   kernel shape: [2048, 1] float32, bias shape: [1] float32.
 */
export function buildTfjsModel(bundle: ModelBundle): tf.Sequential {
  const model = tf.sequential({ name: 'hoaxprotekt_linear' });
  model.add(
    tf.layers.dense({
      name: 'logit',
      units: 1,
      activation: 'sigmoid',
      useBias: true,
      inputShape: [FEATURE_DIM],
    }),
  );

  const kernel = tf.tensor2d(bundle.weights.kernel, [FEATURE_DIM, 1], 'float32');
  const bias = tf.tensor1d([bundle.weights.bias], 'float32');
  try {
    model.layers[0].setWeights([kernel, bias]);
  } finally {
    kernel.dispose();
    bias.dispose();
  }

  return model;
}

/**
 * Runs TensorFlow.js inference for a 2048-element Float32Array feature vector
 * and disposes all intermediate tensors.
 */
export async function predictWithTfjs(
  model: tf.Sequential,
  features: Float32Array,
): Promise<number> {
  if (!(features instanceof Float32Array) || features.length !== FEATURE_DIM) {
    throw new ScanError(
      'INVALID_INPUT',
      `Expected a Float32Array of length ${FEATURE_DIM}.`,
    );
  }

  for (let i = 0; i < FEATURE_DIM; i += 1) {
    if (!Number.isFinite(features[i])) {
      throw new ScanError(
        'INVALID_INPUT',
        'Extracted feature vector contains non-finite values.',
      );
    }
  }

  const input = tf.tensor2d(features, [1, FEATURE_DIM], 'float32');
  let output: tf.Tensor | null = null;
  try {
    const predicted = model.predict(input);
    output = Array.isArray(predicted) ? predicted[0] : predicted;
    const data = await output.data();
    const probability = data[0];
    if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
      throw new ScanError(
        'INFERENCE_FAILED',
        'Model returned an invalid probability value.',
      );
    }
    return probability;
  } catch (err) {
    if (err instanceof ScanError) {
      throw err;
    }
    throw new ScanError(
      'INFERENCE_FAILED',
      'TensorFlow.js inference failed.',
      err,
    );
  } finally {
    input.dispose();
    output?.dispose();
  }
}

/**
 * Manages the active validated model bundle and TensorFlow.js model instance.
 * Threshold is always read dynamically from the loaded canonical bundle.
 */
export class HoaxprotektModelRunner {
  private bundle: ModelBundle | null = null;
  private model: tf.Sequential | null = null;

  getLoadedBundle(): ModelBundle | null {
    return this.bundle;
  }

  isLoaded(): boolean {
    return this.bundle !== null && this.model !== null;
  }

  async loadBundle(rawBundle: unknown): Promise<ModelBundle> {
    let validated: ModelBundle;
    try {
      validated = validateBundle(rawBundle);
    } catch (err) {
      throw new ScanError(
        'INVALID_BUNDLE',
        err instanceof Error ? err.message : 'Model bundle validation failed.',
        err,
      );
    }

    await ensureTfjsBackend();
    const nextModel = buildTfjsModel(validated);

    // Swap cleanly and dispose previous TF.js weights.
    const previousModel = this.model;
    this.bundle = validated;
    this.model = nextModel;
    previousModel?.dispose();

    return validated;
  }

  async scanText(text: string): Promise<ScanInferenceResult> {
    if (typeof text !== 'string') {
      throw new ScanError('INVALID_INPUT', 'Selected text must be a string.');
    }

    if (text.trim().length === 0) {
      throw new ScanError(
        'EMPTY_SELECTION',
        'No text was selected. Highlight suspicious text on a webpage before scanning.',
      );
    }

    if (!this.bundle || !this.model) {
      throw new ScanError(
        'MODEL_NOT_LOADED',
        'No validated global model bundle is loaded yet.',
      );
    }

    let features: Float32Array;
    try {
      features = extractFeatures(text);
    } catch (err) {
      throw new ScanError(
        'INVALID_INPUT',
        'Failed to extract features from the selected text.',
        err,
      );
    }

    const probability = await predictWithTfjs(this.model, features);
    // Always use the dynamic decision threshold from the loaded canonical bundle.
    const label = classifyProbability(probability, this.bundle.threshold);

    return {
      probability,
      label,
      threshold: this.bundle.threshold,
      modelRound: this.bundle.metadata.round,
      modelCreatedBy: this.bundle.metadata.created_by,
      featureSpecVersion: FEATURE_SPEC_VERSION,
      isScreeningSignal: true,
    };
  }

  dispose(): void {
    this.model?.dispose();
    this.model = null;
    this.bundle = null;
  }
}
