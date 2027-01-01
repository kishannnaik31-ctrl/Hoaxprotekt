import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  activateApprovedCandidate,
  approveModelCandidate,
  computeModelIdentity,
  createModelMeta,
  discardModelCandidate,
  getActiveModelMeta,
  getModelCandidate,
  getStoredPreviousModel,
  MODEL_LIFECYCLE_KEYS,
  rollbackToPreviousModel,
  saveModelCandidate,
  type ModelStorage,
} from '../../src/ai/modelLifecycle.ts';

import { FEATURE_DIM, type ModelBundle } from '../../src/ai/inference.ts';
import {
  toCandidateSummary,
  toPreviousModelSummary,
} from '../../src/ai/scanService.ts';

function createBundle() {
  return {
    format: 'hoaxprotekt.linear-model',
    format_version: 1,
    model_type: 'logistic_regression',
    feature_spec_version: 'hoaxprotekt-hash-v1',
    feature_dim: FEATURE_DIM,
    dtype: 'float32',
    threshold: 0.5,
    weights: {
      kernel: Array(FEATURE_DIM).fill(0),
      bias: 0,
    },
    metadata: {
      round: 0,
      created_by: 'training',
    },
  };
}

function createStorage(): ModelStorage & {
  data: Record<string, unknown>;
} {
  const data: Record<string, unknown> = {};

  return {
    data,
    async get(keys) {
      const requested = Array.isArray(keys) ? keys : [keys];
      return Object.fromEntries(
        requested
          .filter((key) => key in data)
          .map((key) => [key, data[key]]),
      );
    },
    async set(items) {
      Object.assign(data, items);
    },
    async remove(keys) {
      for (const key of Array.isArray(keys) ? keys : [keys]) {
        delete data[key];
      }
    },
  };
}

test('stores a validated candidate separately', async () => {
  const storage = createStorage();
  const candidate = await saveModelCandidate(
    storage,
    createBundle(),
    new Date('2027-01-01T00:00:00.000Z'),
  );

  assert.equal(candidate.status, 'pending_review');
  assert.equal(
    storage.data[MODEL_LIFECYCLE_KEYS.CANDIDATE] !== undefined,
    true,
  );
  assert.equal(storage.data.hoaxprotekt_model_bundle, undefined);
});

test('retrieves and revalidates a stored candidate', async () => {
  const storage = createStorage();

  await saveModelCandidate(storage, createBundle());

  const candidate = await getModelCandidate(storage);

  assert.ok(candidate);
  assert.equal(candidate.status, 'pending_review');
  assert.equal(candidate.bundle.feature_dim, FEATURE_DIM);
});

test('rejects an invalid candidate without storing it', async () => {
  const storage = createStorage();
  const invalid = { ...createBundle(), feature_dim: 10 };

  await assert.rejects(
    saveModelCandidate(storage, invalid),
    /feature_dim/,
  );

  assert.equal(
    storage.data[MODEL_LIFECYCLE_KEYS.CANDIDATE],
    undefined,
  );
});

test('discard removes only the candidate', async () => {
  const storage = createStorage();

  storage.data.hoaxprotekt_model_bundle = createBundle();
  await saveModelCandidate(storage, createBundle());

  await discardModelCandidate(storage);

  assert.equal(
    storage.data[MODEL_LIFECYCLE_KEYS.CANDIDATE],
    undefined,
  );
  assert.ok(storage.data.hoaxprotekt_model_bundle);
});

test('returns null when no candidate exists', async () => {
  const storage = createStorage();

  assert.equal(await getModelCandidate(storage), null);
});

test('toCandidateSummary returns null for empty and omits weight arrays', async () => {
  assert.equal(toCandidateSummary(null), null);

  const storage = createStorage();
  const saved = await saveModelCandidate(
    storage,
    {
      ...createBundle(),
      threshold: 0.22,
      metadata: { round: 2, created_by: 'fedavg' },
    },
    new Date('2027-01-01T10:30:00.000Z'),
  );

  const summary = toCandidateSummary(saved);
  assert.deepEqual(summary, {
    status: 'pending_review',
    submittedAt: '2027-01-01T10:30:00.000Z',
    round: 2,
    createdBy: 'fedavg',
    threshold: 0.22,
    featureSpecVersion: 'hoaxprotekt-hash-v1',
  });
  assert.equal('bundle' in (summary ?? {}), false);
  assert.equal('weights' in (summary ?? {}), false);
});

test('invalid candidate save leaves existing active model and candidate untouched', async () => {
  const storage = createStorage();
  const activeBundle = createBundle();
  storage.data.hoaxprotekt_model_bundle = activeBundle;

  await saveModelCandidate(
    storage,
    { ...createBundle(), metadata: { round: 1, created_by: 'fedavg' } },
    new Date('2027-01-01T09:00:00.000Z'),
  );

  await assert.rejects(
    saveModelCandidate(storage, { ...createBundle(), format: 'wrong' }),
    /format/i,
  );
  await assert.rejects(
    saveModelCandidate(storage, { ...createBundle(), threshold: 1 }),
    /threshold/i,
  );

  const retrieved = await getModelCandidate(storage);
  assert.ok(retrieved);
  assert.equal(retrieved.bundle.metadata.round, 1);
  assert.deepEqual(storage.data.hoaxprotekt_model_bundle, activeBundle);
});

test('getModelCandidate rejects corrupted stored candidate records', async () => {
  const storage = createStorage();
  storage.data[MODEL_LIFECYCLE_KEYS.CANDIDATE] = 'not-an-object';
  await assert.rejects(getModelCandidate(storage), /invalid/i);

  storage.data[MODEL_LIFECYCLE_KEYS.CANDIDATE] = {
    bundle: createBundle(),
    status: 'active',
    submittedAt: '2027-01-01T00:00:00.000Z',
  };
  await assert.rejects(getModelCandidate(storage), /metadata/i);

  storage.data[MODEL_LIFECYCLE_KEYS.CANDIDATE] = {
    bundle: createBundle(),
    status: 'pending_review',
    submittedAt: 'not-a-date',
  };
  await assert.rejects(getModelCandidate(storage), /metadata/i);
});

test('explicit approval records metadata and model identity without activating', async () => {
  const storage = createStorage();
  const activeBundle = createBundle();
  storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE] = activeBundle;

  const candidateBundle = {
    ...createBundle(),
    threshold: 0.35,
    metadata: { round: 2, created_by: 'fedavg' },
  };
  await saveModelCandidate(
    storage,
    candidateBundle,
    new Date('2027-01-01T10:00:00.000Z'),
  );

  const approved = await approveModelCandidate(
    storage,
    new Date('2027-01-01T10:05:00.000Z'),
  );

  assert.equal(approved.status, 'approved');
  assert.ok(approved.approval);
  assert.equal(approved.approval.approvedAt, '2027-01-01T10:05:00.000Z');
  assert.equal(approved.approval.round, 2);
  assert.equal(approved.approval.createdBy, 'fedavg');
  assert.equal(approved.approval.featureSpecVersion, 'hoaxprotekt-hash-v1');
  assert.equal(
    approved.approval.modelIdentity,
    computeModelIdentity(approved.bundle),
  );
  // Active model must remain completely untouched by approval.
  assert.deepEqual(storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE], activeBundle);

  // Re-approving an already approved candidate throws.
  await assert.rejects(approveModelCandidate(storage), /already approved/i);

  const summary = toCandidateSummary(approved);
  assert.equal(summary?.status, 'approved');
  assert.equal(summary?.approval?.modelIdentity, approved.approval.modelIdentity);
});

test('cannot activate an unapproved or tampered candidate', async () => {
  const storage = createStorage();
  const activeBundle = createBundle();
  storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE] = activeBundle;

  await saveModelCandidate(storage, {
    ...createBundle(),
    threshold: 0.4,
    metadata: { round: 1, created_by: 'fedavg' },
  });

  let loadCalls = 0;
  await assert.rejects(
    activateApprovedCandidate(storage, async () => {
      loadCalls += 1;
    }),
    /explicitly approved/i,
  );
  assert.equal(loadCalls, 0);
  assert.deepEqual(storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE], activeBundle);

  // Approve, then tamper with a weight value.
  await approveModelCandidate(storage);
  const raw = storage.data[MODEL_LIFECYCLE_KEYS.CANDIDATE] as {
    bundle: ModelBundle;
  };
  raw.bundle.weights.bias = 0.999;

  await assert.rejects(
    activateApprovedCandidate(storage, async () => {
      loadCalls += 1;
    }),
    /integrity/i,
  );
  assert.equal(loadCalls, 0);
  assert.deepEqual(storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE], activeBundle);
});

test('activates approved candidate, preserves previous model, and supports restart recovery', async () => {
  const storage = createStorage();
  const activeBundle = {
    ...createBundle(),
    threshold: 0.22,
    metadata: { round: 0, created_by: 'training' },
  };
  storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE] = activeBundle;
  storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE_META] = createModelMeta(
    activeBundle,
    'global',
    new Date('2027-01-01T08:00:00.000Z'),
  );

  const nextBundle = {
    ...createBundle(),
    threshold: 0.31,
    metadata: { round: 1, created_by: 'fedavg' },
  };
  await saveModelCandidate(storage, nextBundle);
  await approveModelCandidate(storage);

  let runnerBundle: ModelBundle | null = null;
  const result = await activateApprovedCandidate(
    storage,
    async (bundle) => {
      runnerBundle = bundle;
    },
    new Date('2027-01-01T10:15:00.000Z'),
  );

  assert.equal(runnerBundle?.metadata.round, 1);
  assert.equal(result.active.metadata.round, 1);
  assert.equal(result.meta.source, 'local_candidate');
  assert.equal(await getModelCandidate(storage), null);

  // Simulated service-worker restart: read fresh from storage.
  const recoveredMeta = await getActiveModelMeta(storage);
  const recoveredPrev = await getStoredPreviousModel(storage);
  assert.equal(recoveredMeta?.source, 'local_candidate');
  assert.equal(recoveredMeta?.round, 1);
  assert.equal(recoveredPrev?.metadata.round, 0);
  assert.deepEqual(toPreviousModelSummary(recoveredPrev), {
    round: 0,
    createdBy: 'training',
    threshold: 0.22,
    featureSpecVersion: 'hoaxprotekt-hash-v1',
  });
});

test('failed activation leaves active model and candidate intact', async () => {
  const storage = createStorage();
  const activeBundle = {
    ...createBundle(),
    metadata: { round: 0, created_by: 'training' },
  };
  storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE] = activeBundle;

  await saveModelCandidate(storage, {
    ...createBundle(),
    metadata: { round: 1, created_by: 'fedavg' },
  });
  await approveModelCandidate(storage);

  // Case 1: runner fails to load replacement before commit.
  await assert.rejects(
    activateApprovedCandidate(storage, async () => {
      throw new Error('TF.js backend init failed');
    }),
    /TF\.js backend init failed/,
  );
  assert.deepEqual(storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE], activeBundle);
  assert.equal(storage.data[MODEL_LIFECYCLE_KEYS.PREVIOUS], undefined);
  assert.equal((await getModelCandidate(storage))?.status, 'approved');

  // Case 2: storage.set fails after runner load -> runner is rolled back.
  const loadedRounds: number[] = [];
  const failingStorage: ModelStorage = {
    get: (keys) => storage.get(keys),
    remove: (keys) => storage.remove(keys),
    async set() {
      throw new Error('Quota exceeded');
    },
  };

  await assert.rejects(
    activateApprovedCandidate(failingStorage, async (bundle) => {
      loadedRounds.push(bundle.metadata.round);
    }),
    /Quota exceeded/,
  );
  assert.deepEqual(loadedRounds, [1, 0]);
  assert.deepEqual(storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE], activeBundle);
  assert.equal((await getModelCandidate(storage))?.status, 'approved');
});

test('rollback restores previous valid model and rejects missing or corrupted previous model', async () => {
  const storage = createStorage();

  // Missing previous model.
  await assert.rejects(
    rollbackToPreviousModel(storage, async () => {}),
    /No previous model/i,
  );

  const prevBundle = {
    ...createBundle(),
    threshold: 0.22,
    metadata: { round: 0, created_by: 'training' },
  };
  const currentBundle = {
    ...createBundle(),
    threshold: 0.4,
    metadata: { round: 1, created_by: 'fedavg' },
  };
  storage.data[MODEL_LIFECYCLE_KEYS.ACTIVE] = currentBundle;
  storage.data[MODEL_LIFECYCLE_KEYS.PREVIOUS] = prevBundle;

  let restoredRound: number | null = null;
  const rolledBack = await rollbackToPreviousModel(
    storage,
    async (bundle) => {
      restoredRound = bundle.metadata.round;
    },
    new Date('2027-01-01T11:00:00.000Z'),
  );

  assert.equal(restoredRound, 0);
  assert.equal(rolledBack.meta.source, 'rollback');
  assert.equal(rolledBack.active.threshold, 0.22);
  assert.equal(storage.data[MODEL_LIFECYCLE_KEYS.PREVIOUS], undefined);
  assert.equal((await getActiveModelMeta(storage))?.source, 'rollback');

  // Corrupted previous bundle must be rejected without calling runner.
  storage.data[MODEL_LIFECYCLE_KEYS.PREVIOUS] = {
    ...prevBundle,
    feature_dim: 42,
  };
  let corruptLoadCalls = 0;
  await assert.rejects(
    rollbackToPreviousModel(storage, async () => {
      corruptLoadCalls += 1;
    }),
    /feature_dim/,
  );
  assert.equal(corruptLoadCalls, 0);
});
