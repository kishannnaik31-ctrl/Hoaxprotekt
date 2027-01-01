/**
 * Hoaxprotekt browser-side model bundle validation and logistic-regression
 * inference (pure JS/TS reference; TensorFlow.js-compatible weights).
 *
 * Receives a canonical JSON bundle as defined in docs/weight_format.md:
 *   format = "hoaxprotekt.linear-model", format_version = 1,
 *   model_type = "logistic_regression",
 *   feature_spec_version = "hoaxprotekt-hash-v1", feature_dim = 2048,
 *   dtype = "float32", threshold in (0, 1),
 *   weights = { kernel: number[2048], bias: number },
 *   metadata = { round, created_by, notes }.
 *
 * Invalid bundles are rejected, never repaired.
 */

export const FORMAT = "hoaxprotekt.linear-model";
export const FORMAT_VERSION = 1;
export const MODEL_TYPE = "logistic_regression";
export const FEATURE_SPEC_VERSION = "hoaxprotekt-hash-v1";
export const FEATURE_DIM = 2048;

export interface ModelWeights {
  kernel: number[];
  bias: number;
}

export interface ModelMetadata {
  round: number;
  created_by: string;
  notes?: string;
}

export interface ModelBundle {
  format: string;
  format_version: number;
  model_type: string;
  feature_spec_version: string;
  feature_dim: number;
  dtype: string;
  threshold: number;
  weights: ModelWeights;
  metadata: ModelMetadata;
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isFiniteNumber(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * Validate a parsed JSON value against the canonical bundle contract.
 * Throws an Error with a descriptive message on the first violation.
 */
export function validateBundle(raw: unknown): ModelBundle {
  if (!isPlainObject(raw)) {
    throw new Error("Model bundle must be a JSON object");
  }
  const allowedTopLevel = [
    "format",
    "format_version",
    "model_type",
    "feature_spec_version",
    "feature_dim",
    "dtype",
    "threshold",
    "weights",
    "metadata",
  ];
  for (const field of allowedTopLevel) {
    if (!(field in raw)) {
      throw new Error(`Missing required field: ${field}`);
    }
  }
  for (const key of Object.keys(raw)) {
    if (!allowedTopLevel.includes(key)) {
      throw new Error(`Unknown top-level field: ${key}`);
    }
  }
  if (raw.format !== FORMAT) {
    throw new Error(`Unsupported bundle format: ${String(raw.format)}`);
  }
  if (raw.format_version !== FORMAT_VERSION) {
    throw new Error(`Unsupported bundle format_version: ${String(raw.format_version)}`);
  }
  if (raw.model_type !== MODEL_TYPE) {
    throw new Error(`Unsupported model_type: ${String(raw.model_type)}`);
  }
  if (raw.feature_spec_version !== FEATURE_SPEC_VERSION) {
    throw new Error(`Unsupported feature_spec_version: ${String(raw.feature_spec_version)}`);
  }
  if (raw.feature_dim !== FEATURE_DIM) {
    throw new Error(`Unsupported feature_dim: ${String(raw.feature_dim)}`);
  }
  if (raw.dtype !== "float32") {
    throw new Error(`Unsupported dtype: ${String(raw.dtype)}`);
  }
  if (!isFiniteNumber(raw.threshold) || raw.threshold <= 0 || raw.threshold >= 1) {
    throw new Error("threshold must be a number strictly between 0 and 1");
  }
  if (!isPlainObject(raw.weights)) {
    throw new Error("weights must be an object");
  }
  for (const key of Object.keys(raw.weights)) {
    if (key !== "kernel" && key !== "bias") {
      throw new Error(`Unknown weights field: ${key}`);
    }
  }
  const kernel = raw.weights.kernel;
  if (!Array.isArray(kernel)) {
    throw new Error("weights.kernel must be an array");
  }
  if (kernel.length !== FEATURE_DIM) {
    throw new Error(
      `weights.kernel must have length ${FEATURE_DIM}, got ${kernel.length}`
    );
  }
  for (let i = 0; i < kernel.length; i++) {
    if (!isFiniteNumber(kernel[i])) {
      throw new Error(`weights.kernel[${i}] must be a finite number`);
    }
  }
  if (!isFiniteNumber(raw.weights.bias)) {
    throw new Error("weights.bias must be a finite number");
  }
  if (!isPlainObject(raw.metadata)) {
    throw new Error("metadata must be an object");
  }
  if (!Number.isInteger(raw.metadata.round) || (raw.metadata.round as number) < 0) {
    throw new Error("metadata.round must be a non-negative integer");
  }
  if (raw.metadata.created_by !== "training" && raw.metadata.created_by !== "fedavg") {
    throw new Error(`Unsupported metadata.created_by: ${String(raw.metadata.created_by)}`);
  }
  if (raw.metadata.notes !== undefined && typeof raw.metadata.notes !== "string") {
    throw new Error("metadata.notes must be a string when present");
  }

  return {
    format: raw.format,
    format_version: raw.format_version,
    model_type: raw.model_type,
    feature_spec_version: raw.feature_spec_version,
    feature_dim: raw.feature_dim,
    dtype: raw.dtype,
    threshold: raw.threshold,
    weights: {
      kernel: (kernel as number[]).slice(),
      bias: raw.weights.bias,
    },
    metadata: {
      round: raw.metadata.round as number,
      created_by: raw.metadata.created_by as string,
      notes: (raw.metadata.notes as string | undefined) ?? "",
    },
  };
}

/**
 * Probability p(scam | features) for a validated bundle.
 * Accumulates the dot product in float64 in ascending bucket order, matching
 * the Python reference `predict_probability`, then applies the logistic
 * sigmoid in float64.  The returned number is the probability before any
 * thresholding.
 */
export function predictProbability(features: Float32Array, bundle: ModelBundle): number {
  if (!(features instanceof Float32Array) || features.length !== FEATURE_DIM) {
    throw new Error(`features must be a Float32Array of length ${FEATURE_DIM}`);
  }
  const kernel = bundle.weights.kernel;
  if (kernel.length !== FEATURE_DIM) {
    throw new Error("bundle kernel length mismatch");
  }
  let z = 0.0;
  for (let i = 0; i < FEATURE_DIM; i++) {
    const value = features[i];
    if (!Number.isFinite(value)) {
      throw new Error(`features[${i}] must be finite`);
    }
    z += kernel[i] * value;
  }
  z += bundle.weights.bias;
  return 1.0 / (1.0 + Math.exp(-z));
}

/** Apply the bundle's frozen decision threshold: label 1 when p >= threshold. */
export function classifyProbability(probability: number, threshold: number): 0 | 1 {
  if (!Number.isFinite(probability) || probability < 0 || probability > 1) {
    throw new Error("probability must be a finite number in [0, 1]");
  }
  if (!Number.isFinite(threshold) || threshold <= 0 || threshold >= 1) {
    throw new Error("threshold must be a finite number strictly between 0 and 1");
  }
  return probability >= threshold ? 1 : 0;
}
