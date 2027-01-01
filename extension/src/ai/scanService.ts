import type { ScanVerdict } from '../types.ts';
import type {
  ActiveModelSource,
  CandidateApprovalRecord,
  CandidateStatus,
  StoredModelCandidate,
} from './modelLifecycle.ts';
import type { ModelBundle } from './inference.ts';
import type { ClientConfigSummary } from '../api/clientConfig.ts';
import type { ScanInferenceResult } from './tfjsRuntime.ts';

export const BACKEND_BASE_URL = 'https://hoaxprotekt-backend.onrender.com';
export const MAX_SCAN_HISTORY = 25;

export function isSupportedPageUrl(url: string | undefined): boolean {
  if (!url) {
    return false;
  }
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'http:' || parsed.protocol === 'https:';
  } catch {
    return false;
  }
}

export function extractSourceDomain(url: string | undefined): string | undefined {
  if (!url) {
    return undefined;
  }
  try {
    const parsed = new URL(url);
    if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
      return parsed.hostname;
    }
    return undefined;
  } catch {
    return undefined;
  }
}

export function getRiskAssessment(label: 0 | 1): {
  verdict: ScanVerdict;
  summary: string;
} {
  if (label === 1) {
    return {
      verdict: 'high-risk',
      summary: 'Elevated risk signal',
    };
  }
  return {
    verdict: 'low-risk',
    summary: 'No strong scam signal',
  };
}

export interface SerializedExtensionError {
  code: string;
  title: string;
  message: string;
  isTemporary: boolean;
  canCheckAvailability: boolean;
}

export interface StoredScanOutcome {
  id: string;
  summary: string;
  verdict: ScanVerdict;
  probability: number;
  label: 0 | 1;
  threshold: number;
  modelRound: number;
  sourceDomain?: string;
  timestamp: string;
  isScreeningSignal: true;
}

export interface ModelStatusSummary {
  loaded: boolean;
  round: number | null;
  threshold: number | null;
  featureSpecVersion: string | null;
  createdBy: string | null;
  source: ActiveModelSource | null;
  activatedAt: string | null;
}

export interface PreviousModelSummary {
  round: number;
  createdBy: string;
  threshold: number;
  featureSpecVersion: string;
}

export interface ModelCandidateSummary {
  status: CandidateStatus;
  submittedAt: string;
  round: number;
  createdBy: string;
  threshold: number;
  featureSpecVersion: string;
  approval?: CandidateApprovalRecord;
}

export interface ExtensionStateSnapshot {
  modelStatus: ModelStatusSummary;
  previousModel: PreviousModelSummary | null;
  modelCandidate: ModelCandidateSummary | null;
  candidateError: string | null;
  clientConfig: ClientConfigSummary;
  clientConfigError: string | null;
  latestResult: StoredScanOutcome | null;
  latestError: SerializedExtensionError | null;
  history: StoredScanOutcome[];
}

export function toCandidateSummary(
  candidate: StoredModelCandidate | null,
): ModelCandidateSummary | null {
  if (!candidate) {
    return null;
  }

  return {
    status: candidate.status,
    submittedAt: candidate.submittedAt,
    round: candidate.bundle.metadata.round,
    createdBy: candidate.bundle.metadata.created_by,
    threshold: candidate.bundle.threshold,
    featureSpecVersion: candidate.bundle.feature_spec_version,
    ...(candidate.approval ? { approval: candidate.approval } : {}),
  };
}

export function toPreviousModelSummary(
  bundle: ModelBundle | null,
): PreviousModelSummary | null {
  if (!bundle) {
    return null;
  }
  return {
    round: bundle.metadata.round,
    createdBy: bundle.metadata.created_by,
    threshold: bundle.threshold,
    featureSpecVersion: bundle.feature_spec_version,
  };
}

export function toStoredScanOutcome(
  result: ScanInferenceResult,
  pageUrl?: string,
  now: Date = new Date(),
): StoredScanOutcome {
  const { verdict, summary } = getRiskAssessment(result.label);
  const sourceDomain = extractSourceDomain(pageUrl);
  const id = `scan-${now.getTime()}-${Math.floor(Math.random() * 1e6)}`;

  return {
    id,
    summary,
    verdict,
    probability: result.probability,
    label: result.label,
    threshold: result.threshold,
    modelRound: result.modelRound,
    ...(sourceDomain ? { sourceDomain } : {}),
    timestamp: now.toLocaleTimeString([], {
      hour: '2-digit',
      minute: '2-digit',
    }),
    isScreeningSignal: true,
  };
}

export type RuntimeMessage =
  | { type: 'HOAXPROTEKT_GET_STATE' }
  | { type: 'HOAXPROTEKT_REFRESH_MODEL' }
  | { type: 'HOAXPROTEKT_CLEAR_ERROR' }
  | { type: 'HOAXPROTEKT_CLEAR_RESULT' }
  | { type: 'HOAXPROTEKT_SAVE_CANDIDATE'; bundle: unknown }
  | { type: 'HOAXPROTEKT_APPROVE_CANDIDATE' }
  | { type: 'HOAXPROTEKT_ACTIVATE_CANDIDATE' }
  | { type: 'HOAXPROTEKT_DISCARD_CANDIDATE' }
  | { type: 'HOAXPROTEKT_ROLLBACK_MODEL' }
  | {
      type: 'HOAXPROTEKT_SAVE_CLIENT_CREDENTIALS';
      clientId: string;
      clientToken: string;
    }
  | { type: 'HOAXPROTEKT_CLEAR_CLIENT_CREDENTIALS' }
  | { type: 'HOAXPROTEKT_PING' };
