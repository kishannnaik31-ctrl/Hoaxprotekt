import { ArrowUpRight } from 'lucide-react';
import type { ScanRecord } from '../types';
import { EmptyState } from './EmptyState';

interface RecentActivityProps {
  items: ScanRecord[];
  onViewAll: () => void;
}

export function RecentActivity({ items, onViewAll }: RecentActivityProps) {
  return (
    <section className="activity-section" aria-labelledby="recent-activity-heading">
      <div className="activity-header">
        <h2 id="recent-activity-heading" className="section-eyebrow">
          Recent Activity
        </h2>
        <button
          type="button"
          className="text-link"
          onClick={onViewAll}
          aria-label="View scan history"
        >
          <span>History</span>
          <ArrowUpRight size={12} strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>

      {items.length === 0 ? (
        <EmptyState
          title="No scans yet"
          description="Your checked opportunities will appear here."
          variant="compact"
        />
      ) : (
        <ul className="activity-list">
          {items.map((item) => (
            <li key={item.id} className="activity-item">
              <div className="activity-item-top">
                <span className="activity-excerpt">{item.excerpt}</span>
                <span className="activity-time">{item.timestamp}</span>
              </div>
              {item.sourceDomain && (
                <p className="activity-meta">{item.sourceDomain}</p>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
