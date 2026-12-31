import type {
  SerializedExtensionError,
  StoredScanOutcome,
} from '../ai/scanService.ts';
import { ApiErrorNotice } from '../components/ApiErrorNotice';
import { ProtectionStatus } from '../components/ProtectionStatus';
import { RecentActivity } from '../components/RecentActivity';
import { ScanInstructions } from '../components/ScanInstructions';
import { ScanResultNotice } from '../components/ScanResultNotice';
import type { ScanRecord } from '../types';

interface DashboardProps {
  recentScans: ScanRecord[];
  onViewHistory: () => void;
  latestResult?: StoredScanOutcome | null;
  onDismissResult?: () => void;
  apiError?: SerializedExtensionError | null;
  onCheckAvailability?: () => void;
  onDismissError?: () => void;
}

export function Dashboard({
  recentScans,
  onViewHistory,
  latestResult = null,
  onDismissResult,
  apiError = null,
  onCheckAvailability,
  onDismissError,
}: DashboardProps) {
  return (
    <div className="page">
      <ProtectionStatus />
      {apiError && (
        <ApiErrorNotice
          error={apiError}
          onCheckAvailability={onCheckAvailability}
          onDismiss={onDismissError}
        />
      )}
      {!apiError && latestResult && onDismissResult && (
        <ScanResultNotice result={latestResult} onDismiss={onDismissResult} />
      )}
      <ScanInstructions />
      <RecentActivity items={recentScans} onViewAll={onViewHistory} />
    </div>
  );
}
