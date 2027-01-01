import { History as HistoryIcon } from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import type { ScanRecord } from '../types';

interface HistoryProps {
  items: ScanRecord[];
  onBackToDashboard: () => void;
}

export function History({ items, onBackToDashboard }: HistoryProps) {
  return (
    <div className="page">
      <header className="page-header">
        <div>
          <h1 className="editorial-heading page-title">Scan History</h1>
          <p className="page-subtitle">
            Local screening summaries stored on this device. No message text is saved.
          </p>
        </div>
      </header>

      <div className="page-body">
        {items.length === 0 ? (
          <EmptyState
            icon={HistoryIcon}
            title="No scans yet"
            description="Your checked opportunities will appear here. Select suspicious text on any webpage, right-click, and choose Scan with Hoaxprotekt."
            actionLabel="Back to Dashboard"
            onAction={onBackToDashboard}
          />
        ) : (
          <ul className="activity-list">
            {items.map((item) => (
              <li key={item.id} className="activity-item">
                <div className="activity-item-top">
                  <span className="activity-excerpt">{item.excerpt}</span>
                  <span className="activity-time">{item.timestamp}</span>
                </div>
                <p className="activity-meta">
                  {item.probability !== undefined
                    ? `${(item.probability * 100).toFixed(1)}%`
                    : ''}
                  {item.threshold !== undefined
                    ? ` · threshold ${item.threshold}`
                    : ''}
                  {item.sourceDomain ? ` · ${item.sourceDomain}` : ''}
                </p>
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
