import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';

import {
  API_ENDPOINTS,
  BACKEND_ERROR_CODES,
  CLIENT_CONFIG_STORAGE_KEY,
  HoaxprotektApiClient,
  ApiError,
  clearClientCredentials,
  getClientCredentials,
  saveClientCredentials,
  toClientConfigSummary,
} from '../../src/api/index.ts';
import type { ModelStorage } from '../../src/ai/modelLifecycle.ts';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const EXTENSION_ROOT = path.resolve(HERE, '../..');

function createStorage(): ModelStorage & { data: Record<string, unknown> } {
  const data: Record<string, unknown> = {};
  return {
    data,
    async get(keys) {
      const requested = Array.isArray(keys) ? keys : [keys];
      return Object.fromEntries(
        requested.filter((k) => k in data).map((k) => [k, data[k]]),
      );
    },
    async set(items) {
      Object.assign(data, items);
    },
    async remove(keys) {
      for (const k of Array.isArray(keys) ? keys : [keys]) {
        delete data[k];
      }
    },
  };
}

function makeUpdate(clientId: string, numExamples = 50, round = 0) {
  return {
    format_version: 1 as const,
    round,
    client_id: clientId,
    model_id: 'hoaxprotekt-logreg-v1' as const,
    num_examples: numExamples,
    feature_spec_version: 'hoaxprotekt-hash-v1' as const,
    weights: { kernel: Array(2048).fill(0), bias: 0 },
  };
}

test('saves client-1, client-2, and client-3 configurations, restores after restart, updates, and clears', async () => {
  const storage = createStorage();

  assert.equal(await getClientCredentials(storage), null);
  assert.deepEqual(toClientConfigSummary(null), {
    configured: false,
    clientId: null,
  });

  for (const [clientId, token] of [
    ['client-1', 'mock-token-kishan'],
    ['client-2', 'mock-token-krupa'],
    ['client-3', 'mock-token-keshav'],
  ] as const) {
    const saved = await saveClientCredentials(storage, {
      clientId,
      clientToken: token,
    });
    assert.deepEqual(saved.summary, {
      configured: true,
      clientId,
    });
    assert.equal('clientToken' in saved.summary, false);

    // Simulated extension/service-worker restart.
    const restored = await getClientCredentials(storage);
    assert.deepEqual(restored, {
      clientId,
      clientToken: token,
    });
  }

  // Update existing client-3 token.
  const updated = await saveClientCredentials(storage, {
    clientId: 'client-3',
    clientToken: 'mock-token-keshav-rotated',
  });
  assert.equal(updated.summary.clientId, 'client-3');
  assert.equal(
    (await getClientCredentials(storage))?.clientToken,
    'mock-token-keshav-rotated',
  );

  // Clear saved credentials.
  await clearClientCredentials(storage);
  assert.equal(await getClientCredentials(storage), null);
  assert.equal(storage.data[CLIENT_CONFIG_STORAGE_KEY], undefined);
});

test('rejects missing, blank, or invalid credentials without mutating stored credentials', async () => {
  const storage = createStorage();
  await saveClientCredentials(storage, {
    clientId: 'client-1',
    clientToken: 'existing-mock-token',
  });

  await assert.rejects(
    saveClientCredentials(storage, {
      clientId: '',
      clientToken: 'mock-token',
    }),
    /client_id/i,
  );
  await assert.rejects(
    saveClientCredentials(storage, {
      clientId: 'user@example.com',
      clientToken: 'new-token',
    }),
    /client_id/i,
  );
  await assert.rejects(
    saveClientCredentials(storage, {
      clientId: 'client-3',
      clientToken: '   ',
    }),
    /bearer token/i,
  );

  const unchanged = await getClientCredentials(storage);
  assert.equal(unchanged?.clientId, 'client-1');
  assert.equal(unchanged?.clientToken, 'existing-mock-token');
});

test('sends Authorization Bearer ONLY on POST /federated/update, never on GETs, body, or logs, and rejects backend 403 mismatch', async () => {
  const storage = createStorage();
  const secretToken = 'mock-secret-header-only-999';
  await saveClientCredentials(storage, {
    clientId: 'client-3',
    clientToken: secretToken,
  });

  const restored = await getClientCredentials(storage);
  const requests: Array<{ url: string; auth: string | null; body: string }> = [];

  const client = new HoaxprotektApiClient({
    baseUrl: 'https://api.example.test',
    credentials: restored ?? undefined,
    retryPolicy: { maxRetries: 1, baseDelayMs: 5, maxDelayMs: 20 },
    sleep: async () => {},
    fetchImpl: async (input, init) => {
      const headers = (init?.headers ?? {}) as Record<string, string>;
      const url = String(input);
      const body = init?.body ? String(init.body) : '';
      requests.push({
        url,
        auth: headers.Authorization ?? null,
        body,
      });

      if (url.endsWith(API_ENDPOINTS.FEDERATED_UPDATE)) {
        // Simulate backend authorization rejecting mismatched pairing.
        if (headers.Authorization !== `Bearer ${secretToken}`) {
          return new Response(
            JSON.stringify({ code: 'CLIENT_ID_MISMATCH', message: 'Mismatch' }),
            { status: 403, headers: { 'Content-Type': 'application/json' } },
          );
        }
        return new Response(JSON.stringify({ status: 'accepted' }), {
          status: 202,
          headers: { 'Content-Type': 'application/json' },
        });
      }

      return new Response(JSON.stringify({ current_round: 0 }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' },
      });
    },
  });

  await client.getCurrentModel();
  await client.getModelVersion();
  await client.getFederatedStatus();
  const accepted = await client.submitFederatedUpdate(makeUpdate('client-3', 50));

  assert.equal(accepted.status, 'accepted_queued');
  assert.equal(accepted.httpStatus, 202);
  assert.equal(requests.length, 4);
  assert.equal(requests[0].auth, null);
  assert.equal(requests[1].auth, null);
  assert.equal(requests[2].auth, null);
  assert.equal(requests[3].auth, `Bearer ${secretToken}`);
  assert.equal(requests[3].body.includes(secretToken), false);

  // Backend 403 CLIENT_ID_MISMATCH when an explicit wrong token is supplied.
  await assert.rejects(
    () =>
      client.submitFederatedUpdate(makeUpdate('client-3', 50, 1), {
        clientToken: 'wrong-mock-token',
      }),
    (err: unknown) =>
      err instanceof ApiError &&
      err.status === 403 &&
      err.code === BACKEND_ERROR_CODES.CLIENT_ID_MISMATCH &&
      err.isRetryable === false,
  );
  assert.equal(requests.some((r) => r.url.includes('aggregate')), false);

  const logs = JSON.stringify(client.getErrorRecords());
  assert.equal(logs.includes(secretToken), false);
  assert.equal(logs.includes('wrong-mock-token'), false);
});

test('no runtime source calls /federated/aggregate or triggers production submitFederatedUpdate', () => {
  const runtimeFiles = [
    'src/background/index.ts',
    'src/App.tsx',
    'src/pages/Settings.tsx',
    'src/pages/Dashboard.tsx',
    'src/pages/History.tsx',
    'public/content.js',
  ];

  for (const relPath of runtimeFiles) {
    const content = readFileSync(path.join(EXTENSION_ROOT, relPath), 'utf8');
    assert.equal(
      content.includes('federated/aggregate'),
      false,
      `${relPath} must not reference /federated/aggregate`,
    );
    assert.equal(
      content.includes('submitFederatedUpdate'),
      false,
      `${relPath} must not trigger production submitFederatedUpdate`,
    );
  }
});
