import type { LucideIcon } from 'lucide-react';
import { Clock } from 'lucide-react';

interface EmptyStateProps {
  title: string;
  description: string;
  icon?: LucideIcon;
  variant?: 'compact' | 'default' | 'bordered';
  actionLabel?: string;
  onAction?: () => void;
}

export function EmptyState({
  title,
  description,
  icon: Icon = Clock,
  variant = 'default',
  actionLabel,
  onAction,
}: EmptyStateProps) {
  const modifier =
    variant === 'compact'
      ? ' empty-state--compact'
      : variant === 'bordered'
        ? ' empty-state--bordered'
        : '';

  return (
    <div className={`empty-state${modifier}`}>
      <Icon
        size={16}
        strokeWidth={1.6}
        className="empty-state-icon"
        aria-hidden="true"
      />
      <p className="empty-state-title">{title}</p>
      <p className="empty-state-description">{description}</p>
      {actionLabel && onAction && (
        <button
          type="button"
          className="empty-state-action"
          onClick={onAction}
        >
          {actionLabel}
        </button>
      )}
    </div>
  );
}
