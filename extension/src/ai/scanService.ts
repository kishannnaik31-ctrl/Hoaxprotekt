import type { ScanVerdict } from '../types.ts';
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
}

export interface ExtensionStateSnapshot {
  modelStatus: ModelStatusSummary;
  latestResult: StoredScanOutcome | null;
  latestError: SerializedExtensionError | null;
  history: StoredScanOutcome[];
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
  | { type: 'HOAXPROTEKT_PING' };
