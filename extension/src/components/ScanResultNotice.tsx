import { X } from 'lucide-react';
import type { StoredScanOutcome } from '../ai/scanService.ts';

interface ScanResultNoticeProps {
  result: StoredScanOutcome;
  onDismiss: () => void;
}

export function ScanResultNotice({ result, onDismiss }: ScanResultNoticeProps) {
  const isElevated = result.label === 1;
  const percent = `${(result.probability * 100).toFixed(1)}%`;
  const thresholdLabel = result.threshold.toString();

  return (
    <section
      className={
        isElevated
          ? 'scan-result scan-result--elevated'
          : 'scan-result scan-result--clear'
      }
      aria-live="polite"
    >
      <div className="scan-result-header">
        <div>
          <p className="section-eyebrow">Latest Screening Result</p>
          <p className="scan-result-title">{result.summary}</p>
        </div>
        <button
          type="button"
          className="scan-result-dismiss"
          onClick={onDismiss}
          aria-label="Dismiss scan result"
          title="Dismiss"
        >
          <X size={14} strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>

      <div className="scan-result-metrics">
        <span className="scan-result-prob">{percent}</span>
        <span className="scan-result-meta">
          Threshold {thresholdLabel} &middot; Round {result.modelRound}
        </span>
      </div>

      <p className="scan-result-note">
        Screening signal only, not proof.{result.sourceDomain ? ` Source: ${result.sourceDomain}.` : ''}
      </p>
    </section>
  );
}
