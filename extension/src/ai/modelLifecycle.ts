import {
  FEATURE_SPEC_VERSION,
  validateBundle,
  type ModelBundle,
} from './inference.ts';

export const MODEL_LIFECYCLE_KEYS = {
  ACTIVE: 'hoaxprotekt_model_bundle',
  PREVIOUS: 'hoaxprotekt_previous_model_bundle',
  CANDIDATE: 'hoaxprotekt_candidate_model',
  ACTIVE_META: 'hoaxprotekt_active_model_meta',
} as const;

export type CandidateStatus = 'pending_review' | 'approved';
export type ActiveModelSource = 'global' | 'local_candidate' | 'rollback';

export interface CandidateApprovalRecord {
  approvedAt: string;
  round: number;
  featureSpecVersion: string;
  createdBy: string;
  /** Non-reversible digest identifying the exact approved bundle. */
  modelIdentity: string;
}

export interface StoredModelCandidate {
  bundle: ModelBundle;
  status: CandidateStatus;
  submittedAt: string;
  approval?: CandidateApprovalRecord;
}

export interface StoredModelMeta {
  source: ActiveModelSource;
  activatedAt: string;
  round: number;
  createdBy: string;
  threshold: number;
  featureSpecVersion: string;
}

export interface ModelStorage {
  get(keys: string | string[]): Promise<Record<string, unknown>>;
  set(items: Record<string, unknown>): Promise<void>;
  remove(keys: string | string[]): Promise<void>;
}

export type LoadModelIntoRunner = (bundle: ModelBundle) => Promise<unknown>;

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isValidIsoTimestamp(value: unknown): value is string {
  return typeof value === 'string' && Number.isFinite(Date.parse(value));
}

/**
 * Computes a deterministic, non-reversible 64-bit FNV-1a hex identity digest
 * for a validated canonical model bundle without exposing raw weights.
 */
export function computeModelIdentity(bundle: ModelBundle): string {
  const canonical = JSON.stringify({
    format: bundle.format,
    format_version: bundle.format_version,
    model_type: bundle.model_type,
    feature_spec_version: bundle.feature_spec_version,
    feature_dim: bundle.feature_dim,
    dtype: bundle.dtype,
    threshold: bundle.threshold,
    weights: {
      kernel: bundle.weights.kernel,
      bias: bundle.weights.bias,
    },
    metadata: {
      round: bundle.metadata.round,
      created_by: bundle.metadata.created_by,
    },
  });

  let h1 = 0x811c9dc5;
  let h2 = 0x01000193;

  for (let i = 0; i < canonical.length; i += 1) {
    const code = canonical.charCodeAt(i);
    h1 ^= code;
    h1 = Math.imul(h1, 0x01000193);
    h2 ^= code + i;
    h2 = Math.imul(h2, 0x85ebca6b);
  }

  return `${(h1 >>> 0).toString(16).padStart(8, '0')}${(h2 >>> 0).toString(16).padStart(8, '0')}`;
}

function assertFeatureCompatibility(bundle: ModelBundle): void {
  if (bundle.feature_spec_version !== FEATURE_SPEC_VERSION) {
    throw new Error(
      `Incompatible feature specification: expected ${FEATURE_SPEC_VERSION}, got ${bundle.feature_spec_version}.`,
    );
  }
}

function validateApprovalRecord(
  raw: unknown,
  bundle: ModelBundle,
): CandidateApprovalRecord {
  if (!isPlainObject(raw)) {
    throw new Error('Stored candidate approval metadata is invalid.');
  }

  if (!isValidIsoTimestamp(raw.approvedAt)) {
    throw new Error('Stored candidate approval timestamp is invalid.');
  }

  if (
    typeof raw.round !== 'number' ||
    !Number.isInteger(raw.round) ||
    raw.round !== bundle.metadata.round
  ) {
    throw new Error('Stored candidate approval round does not match bundle.');
  }

  if (raw.featureSpecVersion !== bundle.feature_spec_version) {
    throw new Error(
      'Stored candidate approval feature spec does not match bundle.',
    );
  }

  if (raw.createdBy !== bundle.metadata.created_by) {
    throw new Error('Stored candidate approval creator does not match bundle.');
  }

  if (
    typeof raw.modelIdentity !== 'string' ||
    raw.modelIdentity.trim().length === 0
  ) {
    throw new Error('Stored candidate approval model identity is invalid.');
  }

  const expectedIdentity = computeModelIdentity(bundle);
  if (raw.modelIdentity !== expectedIdentity) {
    throw new Error(
      'Candidate bundle integrity check failed: identity does not match approval record.',
    );
  }

  return {
    approvedAt: raw.approvedAt,
    round: raw.round,
    featureSpecVersion: raw.featureSpecVersion,
    createdBy: raw.createdBy,
    modelIdentity: raw.modelIdentity,
  };
}

export function createModelMeta(
  bundle: ModelBundle,
  source: ActiveModelSource,
  now: Date = new Date(),
): StoredModelMeta {
  return {
    source,
    activatedAt: now.toISOString(),
    round: bundle.metadata.round,
    createdBy: bundle.metadata.created_by,
    threshold: bundle.threshold,
    featureSpecVersion: bundle.feature_spec_version,
  };
}

/**
 * Validates and stores a candidate separately from the active model.
 * This function never approves, loads, or activates a model.
 */
export async function saveModelCandidate(
  storage: ModelStorage,
  rawBundle: unknown,
  now: Date = new Date(),
): Promise<StoredModelCandidate> {
  const bundle = validateBundle(rawBundle);

  if (Number.isNaN(now.getTime())) {
    throw new Error('Invalid candidate submission timestamp.');
  }

  const candidate: StoredModelCandidate = {
    bundle,
    status: 'pending_review',
    submittedAt: now.toISOString(),
  };

  await storage.set({
    [MODEL_LIFECYCLE_KEYS.CANDIDATE]: candidate,
  });

  return candidate;
}

/** Retrieves and revalidates a stored candidate (pending_review or approved). */
export async function getModelCandidate(
  storage: ModelStorage,
): Promise<StoredModelCandidate | null> {
  const stored = await storage.get(MODEL_LIFECYCLE_KEYS.CANDIDATE);
  const raw = stored[MODEL_LIFECYCLE_KEYS.CANDIDATE];

  if (raw === undefined) {
    return null;
  }

  if (!isPlainObject(raw)) {
    throw new Error('Stored candidate record is invalid.');
  }

  if (
    (raw.status !== 'pending_review' && raw.status !== 'approved') ||
    !isValidIsoTimestamp(raw.submittedAt)
  ) {
    throw new Error('Stored candidate metadata is invalid.');
  }

  const bundle = validateBundle(raw.bundle);

  if (raw.status === 'approved') {
    const approval = validateApprovalRecord(raw.approval, bundle);
    return {
      bundle,
      status: 'approved',
      submittedAt: raw.submittedAt,
      approval,
    };
  }

  return {
    bundle,
    status: 'pending_review',
    submittedAt: raw.submittedAt,
  };
}

/** Removes only the candidate, never the active or previous model. */
export async function discardModelCandidate(
  storage: ModelStorage,
): Promise<void> {
  await storage.remove(MODEL_LIFECYCLE_KEYS.CANDIDATE);
}

/**
 * Explicitly approves a validated pending candidate without activating it.
 * Structural validation checks format only and does not prove model accuracy.
 */
export async function approveModelCandidate(
  storage: ModelStorage,
  now: Date = new Date(),
): Promise<StoredModelCandidate> {
  if (Number.isNaN(now.getTime())) {
    throw new Error('Invalid approval timestamp.');
  }

  const candidate = await getModelCandidate(storage);
  if (!candidate) {
    throw new Error('No candidate model is available to approve.');
  }

  if (candidate.status === 'approved') {
    throw new Error('Candidate model is already approved.');
  }

  const bundle = validateBundle(candidate.bundle);
  assertFeatureCompatibility(bundle);

  const approved: StoredModelCandidate = {
    bundle,
    status: 'approved',
    submittedAt: candidate.submittedAt,
    approval: {
      approvedAt: now.toISOString(),
      round: bundle.metadata.round,
      featureSpecVersion: bundle.feature_spec_version,
      createdBy: bundle.metadata.created_by,
      modelIdentity: computeModelIdentity(bundle),
    },
  };

  await storage.set({
    [MODEL_LIFECYCLE_KEYS.CANDIDATE]: approved,
  });

  return approved;
}

/** Safely retrieves and revalidates the recoverable previous model bundle. */
export async function getStoredPreviousModel(
  storage: ModelStorage,
): Promise<ModelBundle | null> {
  const stored = await storage.get(MODEL_LIFECYCLE_KEYS.PREVIOUS);
  const raw = stored[MODEL_LIFECYCLE_KEYS.PREVIOUS];
  if (raw === undefined) {
    return null;
  }
  return validateBundle(raw);
}

/** Retrieves metadata describing the currently active model source. */
export async function getActiveModelMeta(
  storage: ModelStorage,
): Promise<StoredModelMeta | null> {
  const stored = await storage.get(MODEL_LIFECYCLE_KEYS.ACTIVE_META);
  const raw = stored[MODEL_LIFECYCLE_KEYS.ACTIVE_META];
  if (!isPlainObject(raw)) {
    return null;
  }

  if (
    (raw.source !== 'global' &&
      raw.source !== 'local_candidate' &&
      raw.source !== 'rollback') ||
    !isValidIsoTimestamp(raw.activatedAt) ||
    typeof raw.round !== 'number' ||
    !Number.isInteger(raw.round) ||
    raw.round < 0 ||
    typeof raw.createdBy !== 'string' ||
    typeof raw.threshold !== 'number' ||
    !Number.isFinite(raw.threshold) ||
    typeof raw.featureSpecVersion !== 'string'
  ) {
    return null;
  }

  return {
    source: raw.source,
    activatedAt: raw.activatedAt,
    round: raw.round,
    createdBy: raw.createdBy,
    threshold: raw.threshold,
    featureSpecVersion: raw.featureSpecVersion,
  };
}

/**
 * Explicitly activates an approved candidate model.
 * - Revalidates candidate, approval identity, and feature compatibility.
 * - Loads into the runtime runner BEFORE committing to persistent storage.
 * - Preserves the current valid active model as the recoverable previous model.
 * - Attempts runner rollback if storage commit fails so state stays consistent.
 */
export async function activateApprovedCandidate(
  storage: ModelStorage,
  loadIntoRunner: LoadModelIntoRunner,
  now: Date = new Date(),
): Promise<{
  active: ModelBundle;
  previous: ModelBundle | null;
  meta: StoredModelMeta;
}> {
  if (Number.isNaN(now.getTime())) {
    throw new Error('Invalid activation timestamp.');
  }

  const candidate = await getModelCandidate(storage);
  if (!candidate) {
    throw new Error('No candidate model is available to activate.');
  }

  if (candidate.status !== 'approved' || !candidate.approval) {
    throw new Error('Candidate model must be explicitly approved before activation.');
  }

  const nextBundle = validateBundle(candidate.bundle);
  assertFeatureCompatibility(nextBundle);

  // Preserve current active model only if it is valid and recoverable.
  const storedActive = await storage.get(MODEL_LIFECYCLE_KEYS.ACTIVE);
  let previousBundle: ModelBundle | null = null;
  if (storedActive[MODEL_LIFECYCLE_KEYS.ACTIVE] !== undefined) {
    try {
      previousBundle = validateBundle(storedActive[MODEL_LIFECYCLE_KEYS.ACTIVE]);
    } catch {
      previousBundle = null;
    }
  }

  // Verify the replacement loads into the inference runner BEFORE mutating storage.
  await loadIntoRunner(nextBundle);

  const meta = createModelMeta(nextBundle, 'local_candidate', now);

  try {
    const items: Record<string, unknown> = {
      [MODEL_LIFECYCLE_KEYS.ACTIVE]: nextBundle,
      [MODEL_LIFECYCLE_KEYS.ACTIVE_META]: meta,
    };
    if (previousBundle) {
      items[MODEL_LIFECYCLE_KEYS.PREVIOUS] = previousBundle;
    }
    await storage.set(items);
    await storage.remove(MODEL_LIFECYCLE_KEYS.CANDIDATE);
  } catch (err) {
    // Keep runtime runner consistent with storage if persistence fails.
    if (previousBundle) {
      try {
        await loadIntoRunner(previousBundle);
      } catch {
        // Original persistence error takes precedence.
      }
    }
    throw new Error(
      err instanceof Error
        ? `Activation failed while saving model state: ${err.message}`
        : 'Activation failed while saving model state.',
      { cause: err },
    );
  }

  return { active: nextBundle, previous: previousBundle, meta };
}

/**
 * Rolls back to the stored previous valid model bundle.
 * - Strictly validates the previous bundle before touching the runner or storage.
 * - Loads into the runner BEFORE committing to storage.
 */
export async function rollbackToPreviousModel(
  storage: ModelStorage,
  loadIntoRunner: LoadModelIntoRunner,
  now: Date = new Date(),
): Promise<{ active: ModelBundle; meta: StoredModelMeta }> {
  if (Number.isNaN(now.getTime())) {
    throw new Error('Invalid rollback timestamp.');
  }

  const stored = await storage.get([
    MODEL_LIFECYCLE_KEYS.ACTIVE,
    MODEL_LIFECYCLE_KEYS.PREVIOUS,
  ]);
  const rawPrevious = stored[MODEL_LIFECYCLE_KEYS.PREVIOUS];
  if (rawPrevious === undefined) {
    throw new Error('No previous model is available for rollback.');
  }

  const previousBundle = validateBundle(rawPrevious);
  assertFeatureCompatibility(previousBundle);

  let currentBundle: ModelBundle | null = null;
  if (stored[MODEL_LIFECYCLE_KEYS.ACTIVE] !== undefined) {
    try {
      currentBundle = validateBundle(stored[MODEL_LIFECYCLE_KEYS.ACTIVE]);
    } catch {
      currentBundle = null;
    }
  }

  // Verify the previous bundle loads before committing rollback.
  await loadIntoRunner(previousBundle);

  const meta = createModelMeta(previousBundle, 'rollback', now);

  try {
    await storage.set({
      [MODEL_LIFECYCLE_KEYS.ACTIVE]: previousBundle,
      [MODEL_LIFECYCLE_KEYS.ACTIVE_META]: meta,
    });
    await storage.remove(MODEL_LIFECYCLE_KEYS.PREVIOUS);
  } catch (err) {
    if (currentBundle) {
      try {
        await loadIntoRunner(currentBundle);
      } catch {
        // Original persistence error takes precedence.
      }
    }
    throw new Error(
      err instanceof Error
        ? `Rollback failed while saving model state: ${err.message}`
        : 'Rollback failed while saving model state.',
      { cause: err },
    );
  }

  return { active: previousBundle, meta };
}
