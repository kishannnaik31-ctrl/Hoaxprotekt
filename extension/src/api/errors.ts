export const BACKEND_ERROR_CODES = {
  MODEL_NOT_INITIALIZED: 'MODEL_NOT_INITIALIZED',
  CLIENT_ID_MISMATCH: 'CLIENT_ID_MISMATCH',
  STALE_ROUND: 'STALE_ROUND',
  FUTURE_ROUND: 'FUTURE_ROUND',
  DUPLICATE_UPDATE: 'DUPLICATE_UPDATE',
  WEIGHT_OUT_OF_RANGE: 'WEIGHT_OUT_OF_RANGE',
  INVALID_REQUEST: 'INVALID_REQUEST',
  MALFORMED_JSON: 'MALFORMED_JSON',
  INTERNAL_ERROR: 'INTERNAL_ERROR',
} as const;

export type KnownBackendErrorCode =
  (typeof BACKEND_ERROR_CODES)[keyof typeof BACKEND_ERROR_CODES];

export type ConflictKind =
  | 'stale_round'
  | 'future_round'
  | 'duplicate_update'
  | 'unknown';

export type ApiErrorReason =
  | 'MODEL_NOT_INITIALIZED'
  | 'WEIGHT_OUT_OF_RANGE'
  | 'CONFLICT'
  | 'VALIDATION_ERROR'
  | 'HTTP_ERROR'
  | 'NETWORK_ERROR';

export interface SafeErrorDetail {
  field?: string;
  loc?: string[];
  type?: string;
  message?: string;
}

export interface SafeUpdateErrorRecord {
  updateId: string;
  endpoint: string;
  status: number | null;
  errorCode: string;
  reason: ApiErrorReason;
  conflictKind?: ConflictKind;
  submittedRound?: number;
  currentRound?: number;
  details?: SafeErrorDetail[];
  message: string;
  retryable: boolean;
  retriesStopped: boolean;
  attemptCount: number;
  timestamp: string;
}

export interface ParsedBackendError {
  code: string;
  backendMessage: string | null;
  submittedRound?: number;
  currentRound?: number;
  details?: SafeErrorDetail[];
}

export interface ApiErrorOptions {
  status: number | null;
  code: string;
  reason: ApiErrorReason;
  userTitle: string;
  userMessage: string;
  isRetryable: boolean;
  isTemporary: boolean;
  isPermanent: boolean;
  updateRejected?: boolean;
  skippedDuplicate?: boolean;
  skippedWhileUnavailable?: boolean;
  conflictKind?: ConflictKind;
  submittedRound?: number;
  currentRound?: number;
  details?: SafeErrorDetail[];
  requiresModelRefresh?: boolean;
  endpoint: string;
  attemptCount?: number;
  cause?: unknown;
}

export class ApiError extends Error {
  readonly status: number | null;
  readonly code: string;
  readonly reason: ApiErrorReason;
  readonly userTitle: string;
  readonly userMessage: string;
  readonly isRetryable: boolean;
  readonly isTemporary: boolean;
  readonly isPermanent: boolean;
  readonly updateRejected: boolean;
  readonly skippedDuplicate: boolean;
  readonly skippedWhileUnavailable: boolean;
  readonly conflictKind?: ConflictKind;
  readonly submittedRound?: number;
  readonly currentRound?: number;
  readonly details?: SafeErrorDetail[];
  readonly requiresModelRefresh: boolean;
  readonly endpoint: string;
  readonly attemptCount: number;

  constructor(options: ApiErrorOptions) {
    super(
      options.userMessage,
      options.cause !== undefined ? { cause: options.cause } : undefined,
    );
    this.name = 'ApiError';
    this.status = options.status;
    this.code = options.code;
    this.reason = options.reason;
    this.userTitle = options.userTitle;
    this.userMessage = options.userMessage;
    this.isRetryable = options.isRetryable;
    this.isTemporary = options.isTemporary;
    this.isPermanent = options.isPermanent;
    this.updateRejected = Boolean(options.updateRejected);
    this.skippedDuplicate = Boolean(options.skippedDuplicate);
    this.skippedWhileUnavailable = Boolean(options.skippedWhileUnavailable);
    this.conflictKind = options.conflictKind;
    this.submittedRound = options.submittedRound;
    this.currentRound = options.currentRound;
    this.details = options.details;
    this.requiresModelRefresh = Boolean(options.requiresModelRefresh);
    this.endpoint = options.endpoint;
    this.attemptCount = options.attemptCount ?? 1;
  }
}

export const MODEL_NOT_INITIALIZED_TITLE = 'Global model unavailable';
export const MODEL_NOT_INITIALIZED_MESSAGE =
  'The global model is unavailable. Please retry later once a valid global model becomes available.';

export const WEIGHT_OUT_OF_RANGE_TITLE = 'Model update rejected';
export const WEIGHT_OUT_OF_RANGE_MESSAGE =
  'This model update was rejected because its weights were out of range. Automatic retries have been stopped for this update.';

export const UPDATE_ACCEPTED_QUEUED_MESSAGE =
  'Model update accepted and queued for aggregation. Aggregation is not complete yet.';

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readString(value: unknown): string | null {
  return typeof value === 'string' && value.trim().length > 0
    ? value.trim()
    : null;
}

function readRound(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0
    ? value
    : undefined;
}

function sanitizeTextForDisplay(text: string): string {
  // Never echo raw numeric arrays or excessively long payload fragments.
  const compacted = text.replace(/\[[^\]]*\]/g, '[redacted]').trim();
  return compacted.length > 240 ? `${compacted.slice(0, 237)}...` : compacted;
}

/**
 * Keeps only structural metadata from 422 INVALID_REQUEST / MALFORMED_JSON
 * details so raw inputs, weights, kernel values, bias, or payload bodies are
 * never stored or displayed.
 */
function sanitizeDetails(raw: unknown): SafeErrorDetail[] | undefined {
  if (raw === undefined || raw === null) {
    return undefined;
  }

  if (typeof raw === 'string') {
    const cleaned = sanitizeTextForDisplay(raw);
    return cleaned ? [{ message: cleaned }] : undefined;
  }

  const items = Array.isArray(raw) ? raw : isRecord(raw) ? [raw] : [];
  const safe: SafeErrorDetail[] = [];

  for (const item of items) {
    if (typeof item === 'string') {
      const cleaned = sanitizeTextForDisplay(item);
      if (cleaned) {
        safe.push({ message: cleaned });
      }
      continue;
    }

    if (!isRecord(item)) {
      continue;
    }

    const entry: SafeErrorDetail = {};
    const field = readString(item.field);
    if (field) {
      entry.field = field;
    }

    if (Array.isArray(item.loc)) {
      const loc = item.loc
        .filter((part) => typeof part === 'string' || typeof part === 'number')
        .map(String);
      if (loc.length > 0) {
        entry.loc = loc;
      }
    }

    const type = readString(item.type);
    if (type) {
      entry.type = type;
    }

    const msg = readString(item.message) ?? readString(item.msg);
    if (msg) {
      entry.message = sanitizeTextForDisplay(msg);
    }

    if (Object.keys(entry).length > 0) {
      safe.push(entry);
    }
  }

  return safe.length > 0 ? safe : undefined;
}

/**
 * Parses backend JSON error responses containing `code` and `message`, plus
 * optional `submitted_round`, `current_round`, and `details` metadata.
 */
export function parseBackendErrorBody(body: unknown): ParsedBackendError {
  if (!isRecord(body)) {
    return { code: 'UNKNOWN_ERROR', backendMessage: null };
  }

  const target = isRecord(body.error)
    ? body.error
    : isRecord(body.detail)
      ? body.detail
      : body;

  const code =
    readString(target.code) ??
    readString(body.code) ??
    'UNKNOWN_ERROR';

  const backendMessage =
    readString(target.message) ??
    readString(body.message) ??
    null;

  const submittedRound =
    readRound(target.submitted_round) ?? readRound(body.submitted_round);
  const currentRound =
    readRound(target.current_round) ?? readRound(body.current_round);

  const rawDetails =
    target.details !== undefined
      ? target.details
      : body.details !== undefined
        ? body.details
        : undefined;

  const details = sanitizeDetails(rawDetails);

  return {
    code,
    backendMessage,
    ...(submittedRound !== undefined ? { submittedRound } : {}),
    ...(currentRound !== undefined ? { currentRound } : {}),
    ...(details !== undefined ? { details } : {}),
  };
}

export function isModelNotInitializedError(
  status: number,
  code: string,
): boolean {
  return status === 503 && code === BACKEND_ERROR_CODES.MODEL_NOT_INITIALIZED;
}

export function isWeightOutOfRangeError(
  status: number,
  code: string,
): boolean {
  return status === 422 && code === BACKEND_ERROR_CODES.WEIGHT_OUT_OF_RANGE;
}

function createConflictError(
  parsed: ParsedBackendError,
  endpoint: string,
  attemptCount: number,
): ApiError {
  const effectiveCode =
    parsed.code !== 'UNKNOWN_ERROR' ? parsed.code : 'HTTP_409';
  const roundSuffix =
    parsed.submittedRound !== undefined && parsed.currentRound !== undefined
      ? ` (submitted round ${parsed.submittedRound}, current round ${parsed.currentRound}).`
      : '.';

  if (effectiveCode === BACKEND_ERROR_CODES.STALE_ROUND) {
    return new ApiError({
      status: 409,
      code: BACKEND_ERROR_CODES.STALE_ROUND,
      reason: 'CONFLICT',
      conflictKind: 'stale_round',
      submittedRound: parsed.submittedRound,
      currentRound: parsed.currentRound,
      requiresModelRefresh: true,
      userTitle: 'Update round is stale',
      userMessage: `This update was trained on an outdated round${roundSuffix} Download the latest global model and repeat training before submitting a new update.`,
      isRetryable: false,
      isTemporary: false,
      isPermanent: true,
      updateRejected: true,
      endpoint,
      attemptCount,
    });
  }

  if (effectiveCode === BACKEND_ERROR_CODES.FUTURE_ROUND) {
    return new ApiError({
      status: 409,
      code: BACKEND_ERROR_CODES.FUTURE_ROUND,
      reason: 'CONFLICT',
      conflictKind: 'future_round',
      submittedRound: parsed.submittedRound,
      currentRound: parsed.currentRound,
      requiresModelRefresh: true,
      userTitle: 'Update round is ahead of server',
      userMessage: `This update targets a future round${roundSuffix} Check the current global model round before submitting a new update.`,
      isRetryable: false,
      isTemporary: false,
      isPermanent: true,
      updateRejected: true,
      endpoint,
      attemptCount,
    });
  }

  if (effectiveCode === BACKEND_ERROR_CODES.DUPLICATE_UPDATE) {
    return new ApiError({
      status: 409,
      code: BACKEND_ERROR_CODES.DUPLICATE_UPDATE,
      reason: 'CONFLICT',
      conflictKind: 'duplicate_update',
      submittedRound: parsed.submittedRound,
      currentRound: parsed.currentRound,
      requiresModelRefresh: false,
      userTitle: 'Duplicate update',
      userMessage: `This client has already submitted an update for this round${roundSuffix} It will not be resent.`,
      isRetryable: false,
      isTemporary: false,
      isPermanent: true,
      updateRejected: true,
      endpoint,
      attemptCount,
    });
  }

  return new ApiError({
    status: 409,
    code: effectiveCode,
    reason: 'CONFLICT',
    conflictKind: 'unknown',
    submittedRound: parsed.submittedRound,
    currentRound: parsed.currentRound,
    requiresModelRefresh: false,
    userTitle: 'Update conflict',
    userMessage: `The update could not be accepted due to a conflict${roundSuffix} Do not blindly retry.`,
    isRetryable: false,
    isTemporary: false,
    isPermanent: true,
    updateRejected: true,
    endpoint,
    attemptCount,
  });
}

function getSafe422Message(parsed: ParsedBackendError): string {
  if (parsed.code === BACKEND_ERROR_CODES.WEIGHT_OUT_OF_RANGE) {
    return WEIGHT_OUT_OF_RANGE_MESSAGE;
  }

  if (parsed.code === BACKEND_ERROR_CODES.INVALID_REQUEST) {
    return parsed.backendMessage
      ? `Invalid request: ${sanitizeTextForDisplay(parsed.backendMessage)}`
      : 'The update request did not match the required backend schema and was rejected.';
  }

  if (parsed.code === BACKEND_ERROR_CODES.MALFORMED_JSON) {
    return parsed.backendMessage
      ? `Malformed JSON: ${sanitizeTextForDisplay(parsed.backendMessage)}`
      : 'The server could not parse the request body as valid JSON and rejected the update.';
  }

  return parsed.backendMessage
    ? sanitizeTextForDisplay(parsed.backendMessage)
    : 'The update was rejected by server validation.';
}

/**
 * Classifies HTTP error responses according to the authoritative Member 2 contract.
 *
 * Retry policy:
 * - 503 MODEL_NOT_INITIALIZED: temporary; no tight retry loop while unavailable.
 * - 409 STALE_ROUND / FUTURE_ROUND / DUPLICATE_UPDATE: never blindly retried.
 * - 422 (all codes, incl. WEIGHT_OUT_OF_RANGE, INVALID_REQUEST, MALFORMED_JSON):
 *   permanently rejected for that exact request; never automatically resent.
 * - 500 INTERNAL_ERROR (and other 5xx / 429): temporary, bounded retries with backoff.
 */
export function classifyHttpError(
  status: number,
  parsed: ParsedBackendError,
  endpoint: string,
  attemptCount: number,
): ApiError {
  if (isModelNotInitializedError(status, parsed.code)) {
    return new ApiError({
      status,
      code: BACKEND_ERROR_CODES.MODEL_NOT_INITIALIZED,
      reason: 'MODEL_NOT_INITIALIZED',
      userTitle: MODEL_NOT_INITIALIZED_TITLE,
      userMessage: MODEL_NOT_INITIALIZED_MESSAGE,
      isRetryable: false,
      isTemporary: true,
      isPermanent: false,
      updateRejected: false,
      requiresModelRefresh: true,
      endpoint,
      attemptCount,
    });
  }

  if (status === 401) {
    return new ApiError({
      status: 401,
      code: parsed.code !== 'UNKNOWN_ERROR' ? parsed.code : 'HTTP_401',
      reason: 'HTTP_ERROR',
      userTitle: 'Authentication required',
      userMessage:
        'A valid client bearer token is required to submit a federated model update.',
      isRetryable: false,
      isTemporary: false,
      isPermanent: true,
      updateRejected: true,
      endpoint,
      attemptCount,
    });
  }

  if (status === 403 && parsed.code === BACKEND_ERROR_CODES.CLIENT_ID_MISMATCH) {
    return new ApiError({
      status: 403,
      code: BACKEND_ERROR_CODES.CLIENT_ID_MISMATCH,
      reason: 'HTTP_ERROR',
      userTitle: 'Client ID mismatch',
      userMessage:
        'The submitted client ID does not match the client bearer token. Update credentials or client ID before submitting.',
      isRetryable: false,
      isTemporary: false,
      isPermanent: true,
      updateRejected: true,
      endpoint,
      attemptCount,
    });
  }

  if (status === 413) {
    return new ApiError({
      status: 413,
      code: parsed.code !== 'UNKNOWN_ERROR' ? parsed.code : 'HTTP_413',
      reason: 'HTTP_ERROR',
      userTitle: 'Payload too large',
      userMessage:
        'The model update payload exceeded the server size limit and was rejected.',
      isRetryable: false,
      isTemporary: false,
      isPermanent: true,
      updateRejected: true,
      endpoint,
      attemptCount,
    });
  }

  if (status === 409) {
    return createConflictError(parsed, endpoint, attemptCount);
  }

  if (status === 422) {
    const isWeightRange = isWeightOutOfRangeError(status, parsed.code);
    const includeDetails =
      parsed.code === BACKEND_ERROR_CODES.INVALID_REQUEST ||
      parsed.code === BACKEND_ERROR_CODES.MALFORMED_JSON;

    return new ApiError({
      status,
      code: parsed.code !== 'UNKNOWN_ERROR' ? parsed.code : 'HTTP_422',
      reason: isWeightRange ? 'WEIGHT_OUT_OF_RANGE' : 'HTTP_ERROR',
      userTitle: 'Model update rejected',
      userMessage: getSafe422Message(parsed),
      details: includeDetails ? parsed.details : undefined,
      isRetryable: false,
      isTemporary: false,
      isPermanent: true,
      updateRejected: true,
      endpoint,
      attemptCount,
    });
  }

  if (status === 500) {
    return new ApiError({
      status: 500,
      code:
        parsed.code !== 'UNKNOWN_ERROR'
          ? parsed.code
          : BACKEND_ERROR_CODES.INTERNAL_ERROR,
      reason: 'HTTP_ERROR',
      userTitle: 'Temporary server failure',
      userMessage:
        'The server encountered an internal error. Please try again later.',
      isRetryable: true,
      isTemporary: true,
      isPermanent: false,
      endpoint,
      attemptCount,
    });
  }

  const isTransientStatus = status === 429 || status > 500;
  const fallbackMessage = isTransientStatus
    ? `The server returned a temporary error (HTTP ${status}). Please try again later.`
    : `Request failed (HTTP ${status}).`;

  return new ApiError({
    status,
    code: parsed.code !== 'UNKNOWN_ERROR' ? parsed.code : `HTTP_${status}`,
    reason: 'HTTP_ERROR',
    userTitle: isTransientStatus ? 'Temporary server issue' : 'Request failed',
    userMessage: parsed.backendMessage
      ? sanitizeTextForDisplay(parsed.backendMessage)
      : fallbackMessage,
    isRetryable: isTransientStatus,
    isTemporary: isTransientStatus,
    isPermanent: !isTransientStatus,
    endpoint,
    attemptCount,
  });
}

export function createValidationError(
  code: string,
  userMessage: string,
  endpoint: string,
): ApiError {
  return new ApiError({
    status: null,
    code,
    reason: 'VALIDATION_ERROR',
    userTitle: 'Invalid model update',
    userMessage,
    isRetryable: false,
    isTemporary: false,
    isPermanent: true,
    updateRejected: true,
    endpoint,
    attemptCount: 0,
  });
}

export function createNetworkError(
  endpoint: string,
  attemptCount: number,
  cause: unknown,
): ApiError {
  return new ApiError({
    status: null,
    code: 'NETWORK_ERROR',
    reason: 'NETWORK_ERROR',
    userTitle: 'Network error',
    userMessage:
      'Unable to reach the Hoaxprotekt backend right now. Please check your connection and try again.',
    isRetryable: true,
    isTemporary: true,
    isPermanent: false,
    endpoint,
    attemptCount,
    cause,
  });
}

/**
 * Builds a privacy-safe debug record that intentionally excludes raw weights,
 * kernel arrays, bias values, feature vectors, labels, messages, raw payloads,
 * or unsanitized backend response bodies.
 */
export function createSafeUpdateErrorRecord(
  updateId: string,
  error: ApiError,
): SafeUpdateErrorRecord {
  const safeMessage =
    error.reason === 'WEIGHT_OUT_OF_RANGE'
      ? WEIGHT_OUT_OF_RANGE_MESSAGE
      : error.reason === 'MODEL_NOT_INITIALIZED'
        ? MODEL_NOT_INITIALIZED_MESSAGE
        : error.reason === 'CONFLICT' ||
            error.reason === 'VALIDATION_ERROR'
          ? error.userMessage
          : error.reason === 'NETWORK_ERROR'
            ? 'Network error while reaching the Hoaxprotekt backend.'
            : error.status !== null
              ? `Backend returned HTTP ${error.status} (${error.code}).`
              : 'Request failed before receiving a backend response.';

  return {
    updateId,
    endpoint: error.endpoint,
    status: error.status,
    errorCode: error.code,
    reason: error.reason,
    ...(error.conflictKind ? { conflictKind: error.conflictKind } : {}),
    ...(error.submittedRound !== undefined
      ? { submittedRound: error.submittedRound }
      : {}),
    ...(error.currentRound !== undefined
      ? { currentRound: error.currentRound }
      : {}),
    ...(error.details !== undefined ? { details: error.details } : {}),
    message: safeMessage,
    retryable: error.isRetryable,
    retriesStopped: error.updateRejected,
    attemptCount: error.attemptCount,
    timestamp: new Date().toISOString(),
  };
}
