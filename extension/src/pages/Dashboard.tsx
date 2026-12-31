import { ProtectionStatus } from '../components/ProtectionStatus';
import { RecentActivity } from '../components/RecentActivity';
import { ScanInstructions } from '../components/ScanInstructions';
import type { ScanRecord } from '../types';

interface DashboardProps {
  recentScans: ScanRecord[];
  onViewHistory: () => void;
}

export function Dashboard({ recentScans, onViewHistory }: DashboardProps) {
  return (
    <div className="page">
      <ProtectionStatus />
      <ScanInstructions />
      <RecentActivity items={recentScans} onViewAll={onViewHistory} />
    </div>
  );
}
