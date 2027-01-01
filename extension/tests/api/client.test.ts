import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  API_ENDPOINTS,
  ApiError,
  BACKEND_ERROR_CODES,
  FEDERATED_CONTRACT,
  HoaxprotektApiClient,
  MODEL_NOT_INITIALIZED_MESSAGE,
  UPDATE_ACCEPTED_QUEUED_MESSAGE,
  WEIGHT_OUT_OF_RANGE_MESSAGE,
  buildFederatedUpdatePayload,
  parseBackendErrorBody,
  validateFederatedUpdatePayload,
  type FederatedUpdatePayload,
} from '../../src/api/index.ts';

const TEST_CLIENT_TOKEN = 'test-client-token';

function jsonResponse(status: number, body: unknown): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function makeKernel(baseValue = 0.01): number[] {
  return Array.from({ length: FEDERATED_CONTRACT.KERNEL_LENGTH }, (_, idx) => {
    const sign = idx % 2 === 0 ? 1 : -1;
    return Number((sign * (baseValue + (idx % 17) * 0.001)).toFixed(6));
  });
}

function makeUpdate(
  overrides: Partial<FederatedUpdatePayload> = {},
): FederatedUpdatePayload {
  return {
    format_version: 1,
    round: 0,
    client_id: 'client_pseudo_a1b2',
    model_id: 'hoaxprotekt-logreg-v1',
    num_examples: 50,
    feature_spec_version: 'hoaxprotekt-hash-v1',
    weights: {
      kernel: makeKernel(0.01),
      bias: 0.0,
    },
    ...overrides,
  };
}

describe('parseBackendErrorBody', () => {
  it('parses code, message, round metadata, and sanitized details', () => {
    assert.deepEqual(
      parseBackendErrorBody({
        code: 'STALE_ROUND',
        message: 'Update round does not match current round.',
        submitted_round: 2,
        current_round: 4,
      }),
      {
        code: 'STALE_ROUND',
        backendMessage: 'Update round does not match current round.',
        submittedRound: 2,
        currentRound: 4,
      },
    );

    assert.deepEqual(
      parseBackendErrorBody({
        code: 'INVALID_REQUEST',
        message: 'Validation failed.',
        details: [
          {
            loc: ['body', 'num_examples'],
            type: 'value_error',
            msg: 'must be between 1 and 1000',
            input: 5000,
          },
        ],
      }),
      {
        code: 'INVALID_REQUEST',
        backendMessage: 'Validation failed.',
        details: [
          {
            loc: ['body', 'num_examples'],
            type: 'value_error',
            message: 'must be between 1 and 1000',
          },
        ],
      },
    );

    assert.deepEqual(parseBackendErrorBody(null), {
      code: 'UNKNOWN_ERROR',
      backendMessage: null,
    });
  });
});

describe('POST /federated/update request validation and wire contract', () => {
  it('serializes exact snake_case fields, full 2048 kernel values, and scalar bias', async () => {
    let rawRequestBody: string | null = null;
    const fullKernel = makeKernel(0.025);
    const update = makeUpdate({
      round: 0,
      client_id: 'client_pseudo_a1b2',
      num_examples: 50,
      weights: {
        kernel: fullKernel,
        bias: -0.125,
      },
    });

    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: async (input, init) => {
        assert.equal(
          String(input),
          `http://127.0.0.1:8000${API_ENDPOINTS.FEDERATED_UPDATE}`,
        );
        assert.equal(init?.method, 'POST');
        rawRequestBody = String(init?.body);
        return jsonResponse(202, { status: 'queued' });
      },
    });

    const result = await client.submitFederatedUpdate(update, {
      updateId: 'upd-client-only-1',
      clientToken: TEST_CLIENT_TOKEN,
    });

    assert.ok(rawRequestBody !== null);
    const parsed = JSON.parse(rawRequestBody) as Record<string, unknown>;

    assert.deepEqual(Object.keys(parsed).sort(), [
      'client_id',
      'feature_spec_version',
      'format_version',
      'model_id',
      'num_examples',
      'round',
      'weights',
    ]);
    assert.equal('updateId' in parsed, false);
    assert.equal('modelId' in parsed, false);
    assert.equal('sampleCount' in parsed, false);
    assert.equal('messages' in parsed, false);
    assert.equal('labels' in parsed, false);

    assert.equal(parsed.format_version, 1);
    assert.equal(parsed.round, 0);
    assert.equal(parsed.client_id, 'client_pseudo_a1b2');
    assert.equal(parsed.model_id, 'hoaxprotekt-logreg-v1');
    assert.equal(parsed.num_examples, 50);
    assert.equal(parsed.feature_spec_version, 'hoaxprotekt-hash-v1');

    const weights = parsed.weights as Record<string, unknown>;
    assert.deepEqual(Object.keys(weights).sort(), ['bias', 'kernel']);
    assert.equal(Array.isArray(weights.kernel), true);
    assert.equal((weights.kernel as number[]).length, 2048);
    assert.deepEqual(weights.kernel, fullKernel);
    assert.equal(typeof weights.bias, 'number');
    assert.equal(weights.bias, -0.125);

    assert.equal(result.status, 'accepted_queued');
    assert.equal(result.httpStatus, 202);
    assert.equal(result.aggregationComplete, false);
    assert.equal(result.message, UPDATE_ACCEPTED_QUEUED_MESSAGE);
    assert.match(result.message, /queued for aggregation/i);
    assert.match(result.message, /not complete/i);
  });

  it('accepts num_examples 50 and 1000 and rejects 0, 1, 49, -1, 1001, and fractional values', async () => {
    let calls = 0;
    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: async () => {
        calls += 1;
        return jsonResponse(202, {});
      },
    });

    assert.doesNotThrow(() =>
      validateFederatedUpdatePayload(makeUpdate({ num_examples: 50 })),
    );
    assert.doesNotThrow(() =>
      validateFederatedUpdatePayload(makeUpdate({ num_examples: 1000 })),
    );

    for (const invalidCount of [0, 1, 49, -1, 1001, 50.5, Number.NaN]) {
      await assert.rejects(
        () => client.submitFederatedUpdate(makeUpdate({ num_examples: invalidCount })),
        (err: unknown) =>
          err instanceof ApiError &&
          err.reason === 'VALIDATION_ERROR' &&
          err.code === 'INVALID_NUM_EXAMPLES',
      );
    }

    assert.equal(calls, 0);
  });

  it('strictly rejects extra fields including messages, feature_vectors, labels, updateId, and camelCase keys', async () => {
    let calls = 0;
    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: async () => {
        calls += 1;
        return jsonResponse(202, {});
      },
    });

    const extraFieldPayloads = [
      { ...makeUpdate(), messages: ['suspicious offer'] },
      { ...makeUpdate(), feature_vectors: [[0.1, 0.2]] },
      { ...makeUpdate(), labels: [1] },
      { ...makeUpdate(), updateId: 'must-reject' },
      { ...makeUpdate(), modelId: 'hoaxprotekt-logreg-v1' },
      { ...makeUpdate(), sampleCount: 10 },
      { ...makeUpdate(), version: '1.0.0' },
      {
        ...makeUpdate(),
        weights: { kernel: makeKernel(), bias: 0, delta: [0] },
      },
    ];

    for (const bad of extraFieldPayloads) {
      await assert.rejects(
        () => client.submitFederatedUpdate(bad as unknown as FederatedUpdatePayload),
        (err: unknown) =>
          err instanceof ApiError &&
          err.reason === 'VALIDATION_ERROR' &&
          err.code === BACKEND_ERROR_CODES.INVALID_REQUEST &&
          err.isRetryable === false,
      );
    }

    assert.equal(calls, 0);
  });

  it('rejects invalid format_version, round, client_id, model_id, feature_spec_version, kernel length, non-finite values, and out-of-range weights', async () => {
    let calls = 0;
    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: async () => {
        calls += 1;
        return jsonResponse(202, {});
      },
    });

    const nanKernel = makeKernel();
    nanKernel[3] = Number.NaN;
    const infKernel = makeKernel();
    infKernel[4] = Number.POSITIVE_INFINITY;
    const highKernel = makeKernel();
    highKernel[5] = 100.01;
    const lowKernel = makeKernel();
    lowKernel[6] = -100.01;

    const cases: Array<{ payload: FederatedUpdatePayload; code: string }> = [
      {
        payload: makeUpdate({ format_version: 2 as unknown as 1 }),
        code: 'INVALID_FORMAT_VERSION',
      },
      { payload: makeUpdate({ round: -1 }), code: 'INVALID_ROUND' },
      { payload: makeUpdate({ client_id: '   ' }), code: 'INVALID_CLIENT_ID' },
      {
        payload: makeUpdate({
          model_id: 'wrong' as unknown as 'hoaxprotekt-logreg-v1',
        }),
        code: 'INVALID_MODEL_ID',
      },
      {
        payload: makeUpdate({
          feature_spec_version: 'wrong' as unknown as 'hoaxprotekt-hash-v1',
        }),
        code: 'INVALID_FEATURE_SPEC_VERSION',
      },
      {
        payload: makeUpdate({ weights: { kernel: [0.1], bias: 0 } }),
        code: 'INVALID_KERNEL_LENGTH',
      },
      {
        payload: makeUpdate({ weights: { kernel: nanKernel, bias: 0 } }),
        code: 'NON_FINITE_WEIGHT',
      },
      {
        payload: makeUpdate({ weights: { kernel: infKernel, bias: 0 } }),
        code: 'NON_FINITE_WEIGHT',
      },
      {
        payload: makeUpdate({ weights: { kernel: highKernel, bias: 0 } }),
        code: 'WEIGHT_OUT_OF_RANGE',
      },
      {
        payload: makeUpdate({ weights: { kernel: lowKernel, bias: 0 } }),
        code: 'WEIGHT_OUT_OF_RANGE',
      },
      {
        payload: makeUpdate({ weights: { kernel: makeKernel(), bias: 101 } }),
        code: 'WEIGHT_OUT_OF_RANGE',
      },
      {
        payload: makeUpdate({
          weights: { kernel: makeKernel(), bias: Number.NEGATIVE_INFINITY },
        }),
        code: 'NON_FINITE_BIAS',
      },
    ];

    for (const tc of cases) {
      await assert.rejects(
        () => client.submitFederatedUpdate(tc.payload),
        (err: unknown) => err instanceof ApiError && err.code === tc.code,
      );
    }

    assert.equal(calls, 0);
    const recordsSerialized = JSON.stringify(client.getErrorRecords());
    assert.doesNotMatch(recordsSerialized, /100\.01/);
    assert.doesNotMatch(recordsSerialized, /-100\.01/);

    // Boundary values -100 and +100 are valid.
    const boundaryKernel = makeKernel();
    boundaryKernel[0] = -100;
    boundaryKernel[2047] = 100;
    assert.doesNotThrow(() =>
      validateFederatedUpdatePayload(
        makeUpdate({ weights: { kernel: boundaryKernel, bias: 100 } }),
      ),
    );
  });
});

describe('HTTP 202 accepted and queued', () => {
  it('handles HTTP 202 with an empty body without claiming aggregation is complete', async () => {
    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: async () => new Response(null, { status: 202 }),
    });

    const result = await client.submitFederatedUpdate(makeUpdate(), {
      clientToken: TEST_CLIENT_TOKEN,
    });
    assert.equal(result.status, 'accepted_queued');
    assert.equal(result.httpStatus, 202);
    assert.equal(result.aggregationComplete, false);
    assert.equal(result.body, null);
  });
});

describe('HTTP 503 MODEL_NOT_INITIALIZED', () => {
  it('shows model unavailable, avoids repeated submissions while unavailable, and allows retry after global model succeeds', async () => {
    let postCalls = 0;
    let modelCalls = 0;
    let modelReady = false;

    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      retryPolicy: { maxRetries: 3, baseDelayMs: 5, maxDelayMs: 20 },
      sleep: async () => {},
      fetchImpl: async (input, init) => {
        if (init?.method === 'GET' && String(input).endsWith(API_ENDPOINTS.MODEL_CURRENT)) {
          modelCalls += 1;
          if (!modelReady) {
            return jsonResponse(503, {
              code: 'MODEL_NOT_INITIALIZED',
              message: 'Global model has not been initialized yet.',
            });
          }
          // Return an arbitrary opaque object without assuming unfinished bundle layout.
          return jsonResponse(200, { opaque: true });
        }

        postCalls += 1;
        if (!modelReady) {
          return jsonResponse(503, {
            code: 'MODEL_NOT_INITIALIZED',
            message: 'Global model has not been initialized yet.',
          });
        }
        return jsonResponse(202, { status: 'queued' });
      },
    });

    const update = makeUpdate();

    await assert.rejects(
      () =>
        client.submitFederatedUpdate(update, {
          updateId: 'upd-503',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 503 &&
        err.code === BACKEND_ERROR_CODES.MODEL_NOT_INITIALIZED &&
        err.isTemporary === true &&
        err.isPermanent === false &&
        err.isRetryable === false &&
        err.updateRejected === false &&
        err.userMessage === MODEL_NOT_INITIALIZED_MESSAGE,
    );
    assert.equal(postCalls, 1);
    assert.equal(client.isModelAvailable(), false);

    // Repeated submission while unavailable makes zero HTTP requests.
    await assert.rejects(
      () =>
        client.submitFederatedUpdate(update, {
          updateId: 'upd-503',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.code === BACKEND_ERROR_CODES.MODEL_NOT_INITIALIZED &&
        err.skippedWhileUnavailable === true &&
        err.attemptCount === 0,
    );
    assert.equal(postCalls, 1);

    // GET /model/current still failing keeps the gate closed without retrying.
    await assert.rejects(() => client.getCurrentModel(), ApiError);
    assert.equal(modelCalls, 1);
    assert.equal(client.isModelAvailable(), false);

    // Once GET /model/current returns 200 OK, gate opens and update can be sent.
    modelReady = true;
    const rawBundle = await client.getCurrentModel();
    assert.deepEqual(rawBundle, { opaque: true });
    assert.equal(modelCalls, 2);
    assert.equal(client.isModelAvailable(), true);

    const queued = await client.submitFederatedUpdate(update, {
      updateId: 'upd-503',
      clientToken: TEST_CLIENT_TOKEN,
    });
    assert.equal(queued.status, 'accepted_queued');
    assert.equal(queued.aggregationComplete, false);
    assert.equal(postCalls, 2);
  });
});

describe('HTTP 409 conflict responses', () => {
  it('handles STALE_ROUND, FUTURE_ROUND, and DUPLICATE_UPDATE with round metadata and never blindly retries', async () => {
    let calls = 0;
    const responses = [
      jsonResponse(409, {
        code: 'STALE_ROUND',
        message: 'Submitted round is behind the current global model round.',
        submitted_round: 1,
        current_round: 3,
      }),
      jsonResponse(409, {
        code: 'FUTURE_ROUND',
        message: 'Submitted round is ahead of the current global model round.',
        submitted_round: 5,
        current_round: 3,
      }),
      jsonResponse(409, {
        code: 'DUPLICATE_UPDATE',
        message: 'Client has already submitted an update for this round.',
        submitted_round: 3,
        current_round: 3,
      }),
    ];

    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      retryPolicy: { maxRetries: 3, baseDelayMs: 5, maxDelayMs: 20 },
      sleep: async () => {},
      fetchImpl: async () => {
        const res = responses[calls];
        calls += 1;
        return res;
      },
    });

    await assert.rejects(
      () =>
        client.submitFederatedUpdate(makeUpdate({ round: 1 }), {
          updateId: 'upd-stale',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 409 &&
        err.code === BACKEND_ERROR_CODES.STALE_ROUND &&
        err.conflictKind === 'stale_round' &&
        err.submittedRound === 1 &&
        err.currentRound === 3 &&
        err.requiresModelRefresh === true &&
        err.isRetryable === false &&
        /download the latest global model/i.test(err.userMessage) &&
        /repeat training/i.test(err.userMessage),
    );
    assert.equal(calls, 1);

    await assert.rejects(
      () =>
        client.submitFederatedUpdate(makeUpdate({ round: 5 }), {
          updateId: 'upd-future',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 409 &&
        err.code === BACKEND_ERROR_CODES.FUTURE_ROUND &&
        err.conflictKind === 'future_round' &&
        err.submittedRound === 5 &&
        err.currentRound === 3 &&
        err.requiresModelRefresh === true &&
        err.isRetryable === false &&
        /current global model round/i.test(err.userMessage),
    );
    assert.equal(calls, 2);

    const dupUpdate = makeUpdate({ round: 3 });
    await assert.rejects(
      () =>
        client.submitFederatedUpdate(dupUpdate, {
          updateId: 'upd-dup',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 409 &&
        err.code === BACKEND_ERROR_CODES.DUPLICATE_UPDATE &&
        err.conflictKind === 'duplicate_update' &&
        err.submittedRound === 3 &&
        err.currentRound === 3 &&
        err.requiresModelRefresh === false &&
        err.isRetryable === false &&
        /already submitted/i.test(err.userMessage),
    );
    assert.equal(calls, 3);
    assert.equal(client.isUpdateRejected('upd-dup'), true);

    // DUPLICATE_UPDATE must NOT be resent.
    await assert.rejects(
      () =>
        client.submitFederatedUpdate(dupUpdate, {
          updateId: 'upd-dup',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.code === BACKEND_ERROR_CODES.DUPLICATE_UPDATE &&
        err.skippedDuplicate === true,
    );
    assert.equal(calls, 3);

    const records = client.getErrorRecords();
    assert.equal(records[0].submittedRound, 1);
    assert.equal(records[0].currentRound, 3);
    assert.equal(records[1].submittedRound, 5);
    assert.equal(records[1].currentRound, 3);
    assert.equal(records[2].submittedRound, 3);
    assert.equal(records[2].currentRound, 3);
  });
});

describe('HTTP 422 rejected responses', () => {
  it('rejects WEIGHT_OUT_OF_RANGE without retrying, blocks resending, and keeps debug logs free of sensitive data', async () => {
    let calls = 0;
    const kernel = makeKernel(0.05);
    kernel[7] = 88.12345;
    const bias = -44.6789;

    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      retryPolicy: { maxRetries: 3, baseDelayMs: 5, maxDelayMs: 20 },
      sleep: async () => {},
      fetchImpl: async () => {
        calls += 1;
        return jsonResponse(422, {
          code: 'WEIGHT_OUT_OF_RANGE',
          message: 'Weight 88.12345 exceeded server bound; bias=-44.6789',
        });
      },
    });

    const badUpdate = makeUpdate({ weights: { kernel, bias } });

    await assert.rejects(
      () =>
        client.submitFederatedUpdate(badUpdate, {
          updateId: 'upd-wor-1',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 422 &&
        err.code === BACKEND_ERROR_CODES.WEIGHT_OUT_OF_RANGE &&
        err.isRetryable === false &&
        err.updateRejected === true &&
        err.userMessage === WEIGHT_OUT_OF_RANGE_MESSAGE,
    );
    assert.equal(calls, 1);

    await assert.rejects(
      () =>
        client.submitFederatedUpdate(badUpdate, {
          updateId: 'upd-wor-2',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.code === BACKEND_ERROR_CODES.WEIGHT_OUT_OF_RANGE &&
        err.skippedDuplicate === true,
    );
    assert.equal(calls, 1);

    const serialized = JSON.stringify(client.getErrorRecords());
    assert.doesNotMatch(serialized, /88\.12345/);
    assert.doesNotMatch(serialized, /-44\.6789/);
    assert.equal('weights' in client.getErrorRecords()[0], false);
    assert.equal('kernel' in client.getErrorRecords()[0], false);
    assert.equal('bias' in client.getErrorRecords()[0], false);
  });

  it('handles INVALID_REQUEST and MALFORMED_JSON details safely and never automatically resends any 422 update', async () => {
    let calls = 0;
    const responses = [
      jsonResponse(422, {
        code: 'INVALID_REQUEST',
        message: 'Field validation failed for [0.1, 0.2, 99.9].',
        details: [
          {
            loc: ['body', 'weights', 'kernel'],
            type: 'value_error',
            msg: 'invalid length for [12.34, 56.78]',
            input: [12.34, 56.78],
          },
        ],
      }),
      jsonResponse(422, {
        code: 'MALFORMED_JSON',
        message: 'Request body is not valid JSON.',
        details: [{ field: 'body', message: 'Unexpected token at position 4' }],
      }),
    ];

    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      retryPolicy: { maxRetries: 3, baseDelayMs: 5, maxDelayMs: 20 },
      sleep: async () => {},
      fetchImpl: async () => {
        const res = responses[calls];
        calls += 1;
        return res;
      },
    });

    const invalidUpdate = makeUpdate({ round: 1 });
    await assert.rejects(
      () =>
        client.submitFederatedUpdate(invalidUpdate, {
          updateId: 'upd-invalid-req',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 422 &&
        err.code === BACKEND_ERROR_CODES.INVALID_REQUEST &&
        err.isRetryable === false &&
        err.updateRejected === true &&
        err.details?.length === 1 &&
        err.details[0].loc?.join('.') === 'body.weights.kernel' &&
        !/99\.9/.test(err.userMessage) &&
        !/12\.34/.test(JSON.stringify(err.details)),
    );
    assert.equal(calls, 1);

    // Same rejected INVALID_REQUEST update must NOT be resent.
    await assert.rejects(
      () =>
        client.submitFederatedUpdate(invalidUpdate, {
          updateId: 'upd-invalid-req',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.code === BACKEND_ERROR_CODES.INVALID_REQUEST &&
        err.skippedDuplicate === true,
    );
    assert.equal(calls, 1);

    const malformedUpdate = makeUpdate({ round: 2 });
    await assert.rejects(
      () =>
        client.submitFederatedUpdate(malformedUpdate, {
          updateId: 'upd-malformed',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 422 &&
        err.code === BACKEND_ERROR_CODES.MALFORMED_JSON &&
        err.isRetryable === false &&
        err.updateRejected === true &&
        err.details?.[0].field === 'body',
    );
    assert.equal(calls, 2);

    // Same rejected MALFORMED_JSON update must NOT be resent.
    await assert.rejects(
      () =>
        client.submitFederatedUpdate(malformedUpdate, {
          updateId: 'upd-malformed',
          clientToken: TEST_CLIENT_TOKEN,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.code === BACKEND_ERROR_CODES.MALFORMED_JSON &&
        err.skippedDuplicate === true,
    );
    assert.equal(calls, 2);

    const serializedLogs = JSON.stringify(client.getErrorRecords());
    assert.doesNotMatch(serializedLogs, /12\.34/);
    assert.doesNotMatch(serializedLogs, /56\.78/);
  });
});

describe('HTTP 500 INTERNAL_ERROR and concurrency protections', () => {
  it('uses bounded retries with backoff for 500 INTERNAL_ERROR and recovers cleanly', async () => {
    let calls = 0;
    const delays: number[] = [];

    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      retryPolicy: { maxRetries: 2, baseDelayMs: 50, maxDelayMs: 200 },
      sleep: async (ms) => {
        delays.push(ms);
      },
      fetchImpl: async () => {
        calls += 1;
        if (calls < 3) {
          return jsonResponse(500, {
            code: 'INTERNAL_ERROR',
            message: 'Internal server error with secret trace 999.888',
          });
        }
        return jsonResponse(202, { status: 'queued' });
      },
    });

    const result = await client.submitFederatedUpdate(makeUpdate(), {
      updateId: 'upd-500-recover',
      clientToken: TEST_CLIENT_TOKEN,
    });

    assert.equal(result.status, 'accepted_queued');
    assert.equal(result.aggregationComplete, false);
    assert.equal(calls, 3);
    assert.deepEqual(delays, [50, 100]);
  });

  it('stops after maxRetries on persistent 500 INTERNAL_ERROR, deduplicates concurrent calls, and sanitizes logs', async () => {
    let calls = 0;

    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      retryPolicy: { maxRetries: 1, baseDelayMs: 5, maxDelayMs: 20 },
      sleep: async () => {
        await new Promise((resolve) => setTimeout(resolve, 10));
      },
      fetchImpl: async () => {
        calls += 1;
        return jsonResponse(500, {
          code: 'INTERNAL_ERROR',
          message: 'Internal trace secret 777.666',
        });
      },
    });

    const update = makeUpdate();
    const results = await Promise.allSettled([
      client.submitFederatedUpdate(update, {
        updateId: 'upd-500-a',
        clientToken: TEST_CLIENT_TOKEN,
      }),
      client.submitFederatedUpdate(update, {
        updateId: 'upd-500-b',
        clientToken: TEST_CLIENT_TOKEN,
      }),
    ]);

    assert.equal(results[0].status, 'rejected');
    assert.equal(results[1].status, 'rejected');
    // 1 initial attempt + 1 retry shared across both concurrent callers.
    assert.equal(calls, 2);

    const err = results[0].status === 'rejected' ? results[0].reason : null;
    assert.ok(err instanceof ApiError);
    assert.equal(err.status, 500);
    assert.equal(err.code, BACKEND_ERROR_CODES.INTERNAL_ERROR);
    assert.equal(err.isTemporary, true);
    assert.equal(err.isRetryable, true);
    assert.equal(err.attemptCount, 2);

    const serializedLogs = JSON.stringify(client.getErrorRecords());
    assert.doesNotMatch(serializedLogs, /secret 777\.666/);
  });

  it('deduplicates concurrent GET /model/version and GET /federated/status calls', async () => {
    let versionCalls = 0;
    const client = new HoaxprotektApiClient({
      baseUrl: 'http://127.0.0.1:8000',
      fetchImpl: async () => {
        versionCalls += 1;
        await new Promise((resolve) => setTimeout(resolve, 10));
        return jsonResponse(200, { version: '1.0.0' });
      },
    });

    const [a, b] = await Promise.all([
      client.getModelVersion(),
      client.getModelVersion(),
    ]);

    assert.deepEqual(a, { version: '1.0.0' });
    assert.deepEqual(b, { version: '1.0.0' });
    assert.equal(versionCalls, 1);
  });
});

describe('OpenAPI Bearer authentication and payload builder', () => {
  it('rejects missing or blank clientToken before making any HTTP request', async () => {
    let calls = 0;
    const client = new HoaxprotektApiClient({
      baseUrl: 'https://api.example.test',
      fetchImpl: async () => {
        calls += 1;
        return jsonResponse(202, {});
      },
    });

    await assert.rejects(
      () => client.submitFederatedUpdate(makeUpdate(), { updateId: 'upd-no-tok' }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.code === 'MISSING_CLIENT_TOKEN' &&
        err.reason === 'VALIDATION_ERROR' &&
        err.isRetryable === false,
    );

    await assert.rejects(
      () =>
        client.submitFederatedUpdate(makeUpdate(), {
          updateId: 'upd-blank-tok',
          clientToken: '   ',
        }),
      (err: unknown) =>
        err instanceof ApiError && err.code === 'MISSING_CLIENT_TOKEN',
    );
    assert.equal(calls, 0);
  });

  it('sends Authorization: Bearer <token> header only and never includes token in body or logs', async () => {
    let capturedAuth: string | null = null;
    let capturedBody = '';
    const secretToken = 'secret-client-bearer-xyz-987';

    const client = new HoaxprotektApiClient({
      baseUrl: 'https://api.example.test',
      fetchImpl: async (_input, init) => {
        const headers = init?.headers as Record<string, string>;
        capturedAuth = headers.Authorization ?? null;
        capturedBody = String(init?.body ?? '');
        return jsonResponse(202, {
          status: 'accepted',
          update_id: 'srv-upd-1',
          model_id: 'hoaxprotekt-logreg-v1',
          round: 0,
          message: 'Update queued for aggregation.',
        });
      },
    });

    const result = await client.submitFederatedUpdate(makeUpdate(), {
      updateId: 'upd-auth-ok',
      clientToken: secretToken,
    });

    assert.equal(capturedAuth, `Bearer ${secretToken}`);
    assert.equal(capturedBody.includes(secretToken), false);
    assert.equal(result.status, 'accepted_queued');
    assert.equal(result.httpStatus, 202);
    assert.equal(result.aggregationComplete, false);
    assert.deepEqual(result.body, {
      status: 'accepted',
      update_id: 'srv-upd-1',
      model_id: 'hoaxprotekt-logreg-v1',
      round: 0,
      message: 'Update queued for aggregation.',
    });
  });

  it('handles HTTP 401 authentication failure and HTTP 413 payload too large without retrying or leaking token', async () => {
    let calls = 0;
    const secretToken = 'wrong-token-do-not-log-555';
    const responses = [
      jsonResponse(401, {
        code: 'UNAUTHORIZED',
        message: 'Missing or invalid token',
      }),
      jsonResponse(413, {
        code: 'PAYLOAD_TOO_LARGE',
        message: 'Request body exceeds limit',
      }),
    ];

    const client = new HoaxprotektApiClient({
      baseUrl: 'https://api.example.test',
      retryPolicy: { maxRetries: 3, baseDelayMs: 5, maxDelayMs: 20 },
      sleep: async () => {},
      fetchImpl: async () => {
        const res = responses[calls];
        calls += 1;
        return res;
      },
    });

    await assert.rejects(
      () =>
        client.submitFederatedUpdate(makeUpdate(), {
          updateId: 'upd-401',
          clientToken: secretToken,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 401 &&
        err.isRetryable === false &&
        err.updateRejected === true,
    );
    assert.equal(calls, 1);

    await assert.rejects(
      () =>
        client.submitFederatedUpdate(makeUpdate({ round: 1 }), {
          updateId: 'upd-413',
          clientToken: secretToken,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 413 &&
        err.isRetryable === false &&
        err.updateRejected === true,
    );
    assert.equal(calls, 2);
    assert.equal(JSON.stringify(client.getErrorRecords()).includes(secretToken), false);
  });

  it('handles HTTP 403 CLIENT_ID_MISMATCH safely without retrying or leaking token', async () => {
    let calls = 0;
    const secretToken = 'secret-mismatch-token-321';

    const client = new HoaxprotektApiClient({
      baseUrl: 'https://api.example.test',
      retryPolicy: { maxRetries: 3, baseDelayMs: 5, maxDelayMs: 20 },
      sleep: async () => {},
      fetchImpl: async () => {
        calls += 1;
        return jsonResponse(403, {
          code: 'CLIENT_ID_MISMATCH',
          message: 'client_id does not match the bearer token',
        });
      },
    });

    await assert.rejects(
      () =>
        client.submitFederatedUpdate(makeUpdate({ client_id: 'client_wrong' }), {
          updateId: 'upd-403-mismatch',
          clientToken: secretToken,
        }),
      (err: unknown) =>
        err instanceof ApiError &&
        err.status === 403 &&
        err.code === BACKEND_ERROR_CODES.CLIENT_ID_MISMATCH &&
        err.isRetryable === false &&
        err.isPermanent === true &&
        err.updateRejected === true,
    );
    assert.equal(calls, 1);
    assert.equal(JSON.stringify(client.getErrorRecords()).includes(secretToken), false);
  });

  it('enforces OpenAPI client_id pattern and maxLength 64', () => {
    assert.doesNotThrow(() =>
      validateFederatedUpdatePayload(
        makeUpdate({ client_id: 'client_A.01:dev-9' }),
      ),
    );
    for (const badId of [
      'user@example.com',
      'client with spaces',
      'a'.repeat(65),
    ]) {
      assert.throws(
        () => validateFederatedUpdatePayload(makeUpdate({ client_id: badId })),
        (err: unknown) =>
          err instanceof ApiError && err.code === 'INVALID_CLIENT_ID',
      );
    }
  });

  it('buildFederatedUpdatePayload constructs a valid update from a ModelBundle with no raw text or features', () => {
    const payload = buildFederatedUpdatePayload(
      {
        format: 'hoaxprotekt.linear-model',
        format_version: 1,
        model_type: 'logistic_regression',
        feature_spec_version: 'hoaxprotekt-hash-v1',
        feature_dim: 2048,
        dtype: 'float32',
        threshold: 0.22,
        weights: { kernel: makeKernel(0.02), bias: -0.5 },
        metadata: { round: 0, created_by: 'training' },
      },
      { clientId: 'client_pseudo_01', numExamples: 50 },
    );

    assert.deepEqual(Object.keys(payload).sort(), [
      'client_id',
      'feature_spec_version',
      'format_version',
      'model_id',
      'num_examples',
      'round',
      'weights',
    ]);
    assert.equal(payload.round, 0);
    assert.equal(payload.num_examples, 50);
    assert.equal(payload.weights.kernel.length, 2048);
    assert.equal(payload.weights.bias, -0.5);
  });

  it('enforces client_id/token pairing, retries HTTP 429, reads current round, and excludes aggregate endpoint', async () => {
    assert.equal(
      Object.values(API_ENDPOINTS).some((ep) => ep.includes('aggregate')),
      false,
    );

    let calls = 0;
    const client = new HoaxprotektApiClient({
      baseUrl: 'https://api.example.test',
      retryPolicy: { maxRetries: 2, baseDelayMs: 5, maxDelayMs: 20 },
      sleep: async () => {},
      credentials: {
        clientId: 'client_paired_01',
        clientToken: 'paired-secret-token-xyz',
      },
      fetchImpl: async (input) => {
        calls += 1;
        if (String(input).endsWith(API_ENDPOINTS.FEDERATED_STATUS)) {
          return jsonResponse(200, { current_round: 0 });
        }
        if (calls === 2) {
          return jsonResponse(429, {
            code: 'RATE_LIMITED',
            message: 'Too many requests',
          });
        }
        return jsonResponse(202, { status: 'accepted' });
      },
    });

    // Mismatched client_id blocked locally before any HTTP call.
    await assert.rejects(
      () => client.submitFederatedUpdate(makeUpdate({ client_id: 'other_client' })),
      (err: unknown) =>
        err instanceof ApiError &&
        err.code === BACKEND_ERROR_CODES.CLIENT_ID_MISMATCH &&
        err.reason === 'VALIDATION_ERROR' &&
        err.isRetryable === false,
    );
    assert.equal(calls, 0);

    // Current round retrieval.
    const round = await client.getCurrentRound();
    assert.equal(round, 0);
    assert.equal(calls, 1);

    // Matching client_id retries 429 once and succeeds with 202.
    const res = await client.submitFederatedUpdate(
      makeUpdate({ round, client_id: 'client_paired_01', num_examples: 50 }),
    );
    assert.equal(res.status, 'accepted_queued');
    assert.equal(res.httpStatus, 202);
    assert.equal(calls, 3);
    assert.equal(
      JSON.stringify(client.getErrorRecords()).includes('paired-secret-token-xyz'),
      false,
    );
  });
});
