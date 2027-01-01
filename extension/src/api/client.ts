import type { ModelBundle } from '../ai/inference.ts';
import {
  ApiError,
  BACKEND_ERROR_CODES,
  MODEL_NOT_INITIALIZED_MESSAGE,
  MODEL_NOT_INITIALIZED_TITLE,
  UPDATE_ACCEPTED_QUEUED_MESSAGE,
  WEIGHT_OUT_OF_RANGE_MESSAGE,
  WEIGHT_OUT_OF_RANGE_TITLE,
  classifyHttpError,
  createNetworkError,
  createSafeUpdateErrorRecord,
  createValidationError,
  parseBackendErrorBody,
  type SafeUpdateErrorRecord,
} from './errors.ts';

export const API_ENDPOINTS = {
  FEDERATED_UPDATE: '/federated/update',
  MODEL_CURRENT: '/model/current',
  MODEL_VERSION: '/model/version',
  FEDERATED_STATUS: '/federated/status',
} as const;

export const FEDERATED_CONTRACT = {
  FORMAT_VERSION: 1,
  MODEL_ID: 'hoaxprotekt-logreg-v1',
  FEATURE_SPEC_VERSION: 'hoaxprotekt-hash-v1',
  KERNEL_LENGTH: 2048,
  MIN_EXAMPLES: 50,
  MAX_EXAMPLES: 1000,
  CLIENT_ID_MAX_LENGTH: 64,
  WEIGHT_MIN: -100,
  WEIGHT_MAX: 100,
} as const;

const CLIENT_ID_PATTERN = /^[A-Za-z0-9._:-]+$/;

const ALLOWED_PAYLOAD_KEYS = new Set([
  'format_version',
  'round',
  'client_id',
  'model_id',
  'num_examples',
  'feature_spec_version',
  'weights',
]);

const ALLOWED_WEIGHT_KEYS = new Set(['kernel', 'bias']);

export interface RetryPolicy {
  /** Number of retries after the initial attempt (e.g., 2 means up to 3 total attempts). */
  maxRetries: number;
  /** Base delay in milliseconds for exponential backoff. */
  baseDelayMs: number;
  /** Upper bound for retry backoff delay in milliseconds. */
  maxDelayMs: number;
}

export const DEFAULT_RETRY_POLICY: RetryPolicy = {
  maxRetries: 2,
  baseDelayMs: 300,
  maxDelayMs: 3000,
};

export interface FederatedModelWeights {
  /** Complete model kernel with exactly 2048 finite numerical values in [-100, 100]. */
  kernel: number[];
  /** Scalar bias value (finite number in [-100, 100]). */
  bias: number;
}

/**
 * Authoritative Member 2 request contract for POST /federated/update.
 * Complete model weights are sent (never weight differences).
 * Extra fields (messages, feature vectors, labels, updateId, camelCase keys)
 * are strictly rejected before any HTTP call.
 */
export interface FederatedUpdatePayload {
  format_version: 1;
  round: number;
  /** Random pseudonymous identifier; never personal information. */
  client_id: string;
  model_id: 'hoaxprotekt-logreg-v1';
  /** Integer from 1 to 1000 inclusive. */
  num_examples: number;
  feature_spec_version: 'hoaxprotekt-hash-v1';
  weights: FederatedModelWeights;
}

export interface SubmitUpdateOptions {
  /**
   * Client-side identifier for tracking retry/rejection state.
   * Never serialized into the POST /federated/update HTTP request body.
   */
  updateId?: string;
  /**
   * Client Bearer token matching OpenAPI security scheme "Client token"
   * (sent as `Authorization: Bearer <token>`). Never hardcoded or logged.
   */
  clientToken?: string;
}

export interface FederatedUpdateAcceptedResult<T = unknown> {
  status: 'accepted_queued' | 'ok';
  httpStatus: number;
  aggregationComplete: false;
  message: string;
  body: T | null;
}

export interface ClientCredentials {
  /** Opaque pseudonymous client ID paired with the client bearer token. */
  clientId: string;
  /** Client Bearer token (never hardcoded in source, payloads, or logs). */
  clientToken: string;
}

export interface ApiClientOptions {
  baseUrl: string;
  fetchImpl?: typeof fetch;
  retryPolicy?: Partial<RetryPolicy>;
  sleep?: (ms: number) => Promise<void>;
  onErrorRecord?: (record: SafeUpdateErrorRecord) => void;
  /** Optional in-memory paired client credentials (never embedded in source). */
  credentials?: ClientCredentials;
}

/**
 * Validates that a client ID and bearer token are both present and well-formed.
 * Never includes the token in error messages.
 */
export function validateClientCredentials(
  credentials: ClientCredentials,
): ClientCredentials {
  const clientId =
    typeof credentials?.clientId === 'string' ? credentials.clientId : '';
  const clientToken =
    typeof credentials?.clientToken === 'string'
      ? credentials.clientToken.trim()
      : '';

  if (
    clientId.length < 1 ||
    clientId.length > FEDERATED_CONTRACT.CLIENT_ID_MAX_LENGTH ||
    !CLIENT_ID_PATTERN.test(clientId)
  ) {
    throw createValidationError(
      'INVALID_CLIENT_ID',
      `client_id must be 1-${FEDERATED_CONTRACT.CLIENT_ID_MAX_LENGTH} characters matching ^[A-Za-z0-9._:-]+$ (opaque pseudonymous ID, never personal info).`,
      API_ENDPOINTS.FEDERATED_UPDATE,
    );
  }

  if (clientToken.length === 0) {
    throw createValidationError(
      'MISSING_CLIENT_TOKEN',
      'A client bearer token is required before submitting a federated model update.',
      API_ENDPOINTS.FEDERATED_UPDATE,
    );
  }

  return { clientId, clientToken };
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function computeBackoffDelay(attemptIndex: number, policy: RetryPolicy): number {
  const delay = policy.baseDelayMs * 2 ** attemptIndex;
  return Math.min(delay, policy.maxDelayMs);
}

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Validates a POST /federated/update payload strictly against the
 * authoritative Member 2 contract before sending. Rejects unexpected/extra
 * fields and never includes raw weights or payload values in error messages.
 */
export function validateFederatedUpdatePayload(
  payload: FederatedUpdatePayload,
): void {
  const endpoint = API_ENDPOINTS.FEDERATED_UPDATE;

  if (!isPlainObject(payload)) {
    throw createValidationError(
      'INVALID_PAYLOAD',
      'Model update payload must be an object.',
      endpoint,
    );
  }

  for (const key of Object.keys(payload)) {
    if (!ALLOWED_PAYLOAD_KEYS.has(key)) {
      throw createValidationError(
        BACKEND_ERROR_CODES.INVALID_REQUEST,
        `Unexpected field "${key}" in model update payload.`,
        endpoint,
      );
    }
  }

  if (
    !Number.isInteger(payload.format_version) ||
    payload.format_version !== FEDERATED_CONTRACT.FORMAT_VERSION
  ) {
    throw createValidationError(
      'INVALID_FORMAT_VERSION',
      `format_version must be integer ${FEDERATED_CONTRACT.FORMAT_VERSION}.`,
      endpoint,
    );
  }

  if (!Number.isInteger(payload.round) || payload.round < 0) {
    throw createValidationError(
      'INVALID_ROUND',
      'round must be a zero-based non-negative integer.',
      endpoint,
    );
  }

  if (
    typeof payload.client_id !== 'string' ||
    payload.client_id.length < 1 ||
    payload.client_id.length > FEDERATED_CONTRACT.CLIENT_ID_MAX_LENGTH ||
    !CLIENT_ID_PATTERN.test(payload.client_id)
  ) {
    throw createValidationError(
      'INVALID_CLIENT_ID',
      `client_id must be 1-${FEDERATED_CONTRACT.CLIENT_ID_MAX_LENGTH} characters matching ^[A-Za-z0-9._:-]+$ (opaque pseudonymous ID, never personal info).`,
      endpoint,
    );
  }

  if (payload.model_id !== FEDERATED_CONTRACT.MODEL_ID) {
    throw createValidationError(
      'INVALID_MODEL_ID',
      `model_id must be exactly "${FEDERATED_CONTRACT.MODEL_ID}".`,
      endpoint,
    );
  }

  if (
    !Number.isInteger(payload.num_examples) ||
    payload.num_examples < FEDERATED_CONTRACT.MIN_EXAMPLES ||
    payload.num_examples > FEDERATED_CONTRACT.MAX_EXAMPLES
  ) {
    throw createValidationError(
      'INVALID_NUM_EXAMPLES',
      `num_examples must be an integer between ${FEDERATED_CONTRACT.MIN_EXAMPLES} and ${FEDERATED_CONTRACT.MAX_EXAMPLES} inclusive.`,
      endpoint,
    );
  }

  if (payload.feature_spec_version !== FEDERATED_CONTRACT.FEATURE_SPEC_VERSION) {
    throw createValidationError(
      'INVALID_FEATURE_SPEC_VERSION',
      `feature_spec_version must be exactly "${FEDERATED_CONTRACT.FEATURE_SPEC_VERSION}".`,
      endpoint,
    );
  }

  if (!isPlainObject(payload.weights)) {
    throw createValidationError(
      'INVALID_WEIGHTS',
      'weights must be an object containing kernel and bias.',
      endpoint,
    );
  }

  for (const key of Object.keys(payload.weights)) {
    if (!ALLOWED_WEIGHT_KEYS.has(key)) {
      throw createValidationError(
        BACKEND_ERROR_CODES.INVALID_REQUEST,
        `Unexpected field "weights.${key}" in model update payload.`,
        endpoint,
      );
    }
  }

  const { kernel, bias } = payload.weights;

  if (
    !Array.isArray(kernel) ||
    kernel.length !== FEDERATED_CONTRACT.KERNEL_LENGTH
  ) {
    throw createValidationError(
      'INVALID_KERNEL_LENGTH',
      `weights.kernel must contain exactly ${FEDERATED_CONTRACT.KERNEL_LENGTH} numerical values.`,
      endpoint,
    );
  }

  for (let i = 0; i < kernel.length; i += 1) {
    const value = kernel[i];
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw createValidationError(
        'NON_FINITE_WEIGHT',
        'weights.kernel must contain only finite numerical values.',
        endpoint,
      );
    }
    if (
      value < FEDERATED_CONTRACT.WEIGHT_MIN ||
      value > FEDERATED_CONTRACT.WEIGHT_MAX
    ) {
      throw createValidationError(
        BACKEND_ERROR_CODES.WEIGHT_OUT_OF_RANGE,
        `weights.kernel values must be within [${FEDERATED_CONTRACT.WEIGHT_MIN}, ${FEDERATED_CONTRACT.WEIGHT_MAX}].`,
        endpoint,
      );
    }
  }

  if (typeof bias !== 'number' || !Number.isFinite(bias)) {
    throw createValidationError(
      'NON_FINITE_BIAS',
      'weights.bias must be a single finite numerical value.',
      endpoint,
    );
  }

  if (
    bias < FEDERATED_CONTRACT.WEIGHT_MIN ||
    bias > FEDERATED_CONTRACT.WEIGHT_MAX
  ) {
    throw createValidationError(
      BACKEND_ERROR_CODES.WEIGHT_OUT_OF_RANGE,
      `weights.bias must be within [${FEDERATED_CONTRACT.WEIGHT_MIN}, ${FEDERATED_CONTRACT.WEIGHT_MAX}].`,
      endpoint,
    );
  }
}

/**
 * Builds a strictly validated POST /federated/update payload from a canonical
 * ModelBundle (e.g. from local training). Never includes raw text, feature
 * vectors, or training labels.
 */
export function buildFederatedUpdatePayload(
  bundle: ModelBundle,
  params: { clientId: string; numExamples: number },
): FederatedUpdatePayload {
  const payload: FederatedUpdatePayload = {
    format_version: FEDERATED_CONTRACT.FORMAT_VERSION,
    round: bundle.metadata.round,
    client_id: params.clientId,
    model_id: FEDERATED_CONTRACT.MODEL_ID,
    num_examples: params.numExamples,
    feature_spec_version:
      bundle.feature_spec_version as 'hoaxprotekt-hash-v1',
    weights: {
      kernel: [...bundle.weights.kernel],
      bias: bundle.weights.bias,
    },
  };
  validateFederatedUpdatePayload(payload);
  return payload;
}

/**
 * Produces a non-reversible hex digest of the exact contract fields so
 * rejected updates (422 or DUPLICATE_UPDATE) cannot be resent without storing
 * raw weights.
 */
function computeUpdateDigest(payload: FederatedUpdatePayload): string {
  const canonical = JSON.stringify(
    {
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
    },
    (_key, value) =>
      typeof value === 'number' && !Number.isFinite(value)
        ? String(value)
        : value,
  );

  // Two independent 32-bit FNV-1a passes for a compact 64-bit hex digest.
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

async function readOptionalJsonBody<T>(response: Response): Promise<T | null> {
  try {
    const text = await response.text();
    if (!text) {
      return null;
    }
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

async function readErrorBody(response: Response): Promise<unknown> {
  const contentType = response.headers.get('content-type') ?? '';
  if (contentType.includes('application/json')) {
    try {
      return await response.json();
    } catch {
      return null;
    }
  }

  try {
    const text = await response.text();
    if (!text) {
      return null;
    }
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/**
 * Federated backend API client intended to run ONLY inside the Chrome MV3
 * background service worker (never directly from popup or content scripts).
 *
 * CORS & MV3 architecture note:
 * - The backend currently has no CORS support.
 * - Required Manifest V3 host permission for local development backend:
 *   `http://127.0.0.1:8000/*`
 */
export class HoaxprotektApiClient {
  private readonly baseUrl: string;
  private readonly fetchImpl: typeof fetch;
  private readonly retryPolicy: RetryPolicy;
  private readonly sleep: (ms: number) => Promise<void>;
  private readonly onErrorRecord?: (record: SafeUpdateErrorRecord) => void;

  /** Tracks rejected updateIds (422 and DUPLICATE_UPDATE; never stores raw weights). */
  private readonly rejectedUpdateIds = new Set<string>();
  /** Tracks non-reversible digests of rejected updates (never stores raw weights). */
  private readonly rejectedPayloadDigests = new Map<string, ApiError>();
  /** Tracks in-flight requests to prevent duplicate concurrent network calls. */
  private readonly inFlightRequests = new Map<string, Promise<unknown>>();
  /** Privacy-safe debug records for failed model update attempts. */
  private readonly updateErrorRecords: SafeUpdateErrorRecord[] = [];
  /** Gate preventing repeated update sends while global model is unavailable. */
  private modelUnavailable = false;
  /** Optional paired client credentials stored strictly in memory. */
  private credentials: ClientCredentials | null = null;
  private updateSequence = 0;

  constructor(options: ApiClientOptions) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, '');
    this.fetchImpl = options.fetchImpl ?? ((...args) => globalThis.fetch(...args));
    this.retryPolicy = { ...DEFAULT_RETRY_POLICY, ...options.retryPolicy };
    this.sleep = options.sleep ?? defaultSleep;
    this.onErrorRecord = options.onErrorRecord;
    if (options.credentials) {
      this.credentials = validateClientCredentials(options.credentials);
    }
  }

  setClientCredentials(credentials: ClientCredentials | null): void {
    this.credentials = credentials
      ? validateClientCredentials(credentials)
      : null;
  }

  getErrorRecords(): readonly SafeUpdateErrorRecord[] {
    return [...this.updateErrorRecords];
  }

  clearErrorRecords(): void {
    this.updateErrorRecords.length = 0;
  }

  isUpdateRejected(updateId: string): boolean {
    return this.rejectedUpdateIds.has(updateId);
  }

  isModelAvailable(): boolean {
    return !this.modelUnavailable;
  }

  private recordUpdateError(updateId: string, error: ApiError): void {
    const record = createSafeUpdateErrorRecord(updateId, error);
    this.updateErrorRecords.push(record);
    this.onErrorRecord?.(record);
  }

  private createRejectedDuplicateError(previous?: ApiError): ApiError {
    if (previous?.code === BACKEND_ERROR_CODES.DUPLICATE_UPDATE) {
      return new ApiError({
        status: 409,
        code: BACKEND_ERROR_CODES.DUPLICATE_UPDATE,
        reason: 'CONFLICT',
        conflictKind: 'duplicate_update',
        submittedRound: previous.submittedRound,
        currentRound: previous.currentRound,
        userTitle: previous.userTitle,
        userMessage: previous.userMessage,
        isRetryable: false,
        isTemporary: false,
        isPermanent: true,
        updateRejected: true,
        skippedDuplicate: true,
        endpoint: API_ENDPOINTS.FEDERATED_UPDATE,
        attemptCount: 0,
      });
    }

    const code = previous?.code ?? BACKEND_ERROR_CODES.WEIGHT_OUT_OF_RANGE;
    const isWeightRange = code === BACKEND_ERROR_CODES.WEIGHT_OUT_OF_RANGE;

    return new ApiError({
      status: previous?.status ?? 422,
      code,
      reason: isWeightRange ? 'WEIGHT_OUT_OF_RANGE' : 'HTTP_ERROR',
      userTitle: previous?.userTitle ?? WEIGHT_OUT_OF_RANGE_TITLE,
      userMessage: previous?.userMessage ?? WEIGHT_OUT_OF_RANGE_MESSAGE,
      details: previous?.details,
      isRetryable: false,
      isTemporary: false,
      isPermanent: true,
      updateRejected: true,
      skippedDuplicate: true,
      endpoint: API_ENDPOINTS.FEDERATED_UPDATE,
      attemptCount: 0,
    });
  }

  private createModelUnavailableGateError(): ApiError {
    return new ApiError({
      status: 503,
      code: BACKEND_ERROR_CODES.MODEL_NOT_INITIALIZED,
      reason: 'MODEL_NOT_INITIALIZED',
      userTitle: MODEL_NOT_INITIALIZED_TITLE,
      userMessage: MODEL_NOT_INITIALIZED_MESSAGE,
      isRetryable: false,
      isTemporary: true,
      isPermanent: false,
      updateRejected: false,
      skippedWhileUnavailable: true,
      requiresModelRefresh: true,
      endpoint: API_ENDPOINTS.FEDERATED_UPDATE,
      attemptCount: 0,
    });
  }

  private runDeduplicated<T>(
    key: string,
    operation: () => Promise<T>,
  ): Promise<T> {
    const existing = this.inFlightRequests.get(key) as Promise<T> | undefined;
    if (existing) {
      return existing;
    }

    const promise = operation().finally(() => {
      if (this.inFlightRequests.get(key) === promise) {
        this.inFlightRequests.delete(key);
      }
    });

    this.inFlightRequests.set(key, promise);
    return promise;
  }

  private async requestWithRetry<T>(
    endpoint: string,
    init: RequestInit,
    handleResponse: (response: Response) => Promise<T>,
  ): Promise<T> {
    const url = `${this.baseUrl}${endpoint}`;
    const maxAttempts = this.retryPolicy.maxRetries + 1;
    let lastError: ApiError | null = null;

    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      let response: Response;

      try {
        response = await this.fetchImpl(url, init);
      } catch (cause) {
        lastError = createNetworkError(endpoint, attempt, cause);
        if (attempt < maxAttempts) {
          await this.sleep(computeBackoffDelay(attempt - 1, this.retryPolicy));
          continue;
        }
        throw lastError;
      }

      if (response.ok) {
        return handleResponse(response);
      }

      const body = await readErrorBody(response);
      const parsed = parseBackendErrorBody(body);
      const error = classifyHttpError(
        response.status,
        parsed,
        endpoint,
        attempt,
      );
      lastError = error;

      if (error.reason === 'MODEL_NOT_INITIALIZED') {
        this.modelUnavailable = true;
      }

      if (!error.isRetryable || attempt >= maxAttempts) {
        throw error;
      }

      await this.sleep(computeBackoffDelay(attempt - 1, this.retryPolicy));
    }

    throw (
      lastError ??
      new ApiError({
        status: null,
        code: 'UNKNOWN_ERROR',
        reason: 'HTTP_ERROR',
        userTitle: 'Request failed',
        userMessage: 'The request could not be completed.',
        isRetryable: false,
        isTemporary: false,
        isPermanent: false,
        endpoint,
        attemptCount: maxAttempts,
      })
    );
  }

  private shouldPermanentlyBlockUpdate(error: ApiError): boolean {
    return (
      error.status === 422 ||
      error.code === BACKEND_ERROR_CODES.DUPLICATE_UPDATE
    );
  }

  async submitFederatedUpdate<T = unknown>(
    payload: FederatedUpdatePayload,
    options?: SubmitUpdateOptions,
  ): Promise<FederatedUpdateAcceptedResult<T>> {
    this.updateSequence += 1;
    const updateId = options?.updateId ?? `upd-${this.updateSequence}`;

    // Validate strictly against the Member 2 contract before touching the network.
    try {
      validateFederatedUpdatePayload(payload);
    } catch (caught) {
      if (caught instanceof ApiError) {
        this.recordUpdateError(updateId, caught);
      }
      throw caught;
    }

    // Resolve caller-supplied or configured paired client Bearer token.
    const explicitToken =
      typeof options?.clientToken === 'string'
        ? options.clientToken.trim()
        : '';
    const clientToken = explicitToken || this.credentials?.clientToken || '';

    if (clientToken.length === 0) {
      const error = createValidationError(
        'MISSING_CLIENT_TOKEN',
        'A client bearer token is required before submitting a federated model update.',
        API_ENDPOINTS.FEDERATED_UPDATE,
      );
      this.recordUpdateError(updateId, error);
      throw error;
    }

    // Enforce client_id / token pairing whenever paired credentials are configured.
    if (this.credentials && payload.client_id !== this.credentials.clientId) {
      const error = createValidationError(
        BACKEND_ERROR_CODES.CLIENT_ID_MISMATCH,
        'Configured client_id does not match the payload client_id.',
        API_ENDPOINTS.FEDERATED_UPDATE,
      );
      this.recordUpdateError(updateId, error);
      throw error;
    }

    const digest = computeUpdateDigest(payload);

    // Never automatically resend a rejected 422 or DUPLICATE_UPDATE request.
    if (
      this.rejectedUpdateIds.has(updateId) ||
      this.rejectedPayloadDigests.has(digest)
    ) {
      const previous = this.rejectedPayloadDigests.get(digest);
      const error = this.createRejectedDuplicateError(previous);
      this.recordUpdateError(updateId, error);
      throw error;
    }

    // Do not repeatedly resend updates while the global model remains unavailable.
    if (this.modelUnavailable) {
      const error = this.createModelUnavailableGateError();
      this.recordUpdateError(updateId, error);
      throw error;
    }

    // Serialize strictly the confirmed snake_case contract fields.
    const wireBody: FederatedUpdatePayload = {
      format_version: payload.format_version,
      round: payload.round,
      client_id: payload.client_id,
      model_id: payload.model_id,
      num_examples: payload.num_examples,
      feature_spec_version: payload.feature_spec_version,
      weights: {
        kernel: [...payload.weights.kernel],
        bias: payload.weights.bias,
      },
    };

    const inFlightKey = `POST:${API_ENDPOINTS.FEDERATED_UPDATE}:${digest}`;

    try {
      return await this.runDeduplicated<FederatedUpdateAcceptedResult<T>>(
        inFlightKey,
        () =>
          this.requestWithRetry<FederatedUpdateAcceptedResult<T>>(
            API_ENDPOINTS.FEDERATED_UPDATE,
            {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                Authorization: `Bearer ${clientToken}`,
              },
              body: JSON.stringify(wireBody),
            },
            async (response) => {
              const body = await readOptionalJsonBody<T>(response);
              if (response.status === 202) {
                return {
                  status: 'accepted_queued',
                  httpStatus: 202,
                  aggregationComplete: false,
                  message: UPDATE_ACCEPTED_QUEUED_MESSAGE,
                  body,
                };
              }
              return {
                status: 'ok',
                httpStatus: response.status,
                aggregationComplete: false,
                message: UPDATE_ACCEPTED_QUEUED_MESSAGE,
                body,
              };
            },
          ),
      );
    } catch (caught) {
      if (caught instanceof ApiError) {
        if (this.shouldPermanentlyBlockUpdate(caught)) {
          this.rejectedUpdateIds.add(updateId);
          this.rejectedPayloadDigests.set(digest, caught);
        }
        this.recordUpdateError(updateId, caught);
      }
      throw caught;
    }
  }

  /**
   * Fetches the raw response from GET /model/current without assuming or
   * parsing the unfinished global model bundle layout.
   */
  async getCurrentModel<T = unknown>(): Promise<T> {
    return this.runDeduplicated<T>(`GET:${API_ENDPOINTS.MODEL_CURRENT}`, () =>
      this.requestWithRetry<T>(
        API_ENDPOINTS.MODEL_CURRENT,
        { method: 'GET' },
        async (response) => {
          const data = (await response.json()) as T;
          // Re-open update submission after 503 without parsing bundle internals.
          this.modelUnavailable = false;
          return data;
        },
      ),
    );
  }

  async getModelVersion<T = unknown>(): Promise<T> {
    return this.runDeduplicated<T>(`GET:${API_ENDPOINTS.MODEL_VERSION}`, () =>
      this.requestWithRetry<T>(
        API_ENDPOINTS.MODEL_VERSION,
        { method: 'GET' },
        async (response) => (await response.json()) as T,
      ),
    );
  }

  async getFederatedStatus<T = unknown>(): Promise<T> {
    return this.runDeduplicated<T>(`GET:${API_ENDPOINTS.FEDERATED_STATUS}`, () =>
      this.requestWithRetry<T>(
        API_ENDPOINTS.FEDERATED_STATUS,
        { method: 'GET' },
        async (response) => (await response.json()) as T,
      ),
    );
  }

  /** Reads the active global round from GET /federated/status before building an update. */
  async getCurrentRound(): Promise<number> {
    const status = await this.getFederatedStatus<Record<string, unknown>>();
    const round = status?.current_round;
    if (typeof round !== 'number' || !Number.isInteger(round) || round < 0) {
      throw createValidationError(
        'INVALID_ROUND',
        'Backend federated status did not return a valid non-negative integer current_round.',
        API_ENDPOINTS.FEDERATED_STATUS,
      );
    }
    return round;
  }
}
