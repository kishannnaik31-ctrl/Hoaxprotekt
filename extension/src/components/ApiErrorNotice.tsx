import type { SerializedExtensionError } from '../ai/scanService.ts';

interface ApiErrorNoticeProps {
  error: SerializedExtensionError | null;
  onCheckAvailability?: () => void;
  onDismiss?: () => void;
}

export function ApiErrorNotice({
  error,
  onCheckAvailability,
  onDismiss,
}: ApiErrorNoticeProps) {
  if (!error) {
    return null;
  }

  const isTemporary = error.isTemporary || error.canCheckAvailability;

  return (
    <div
      className={
        isTemporary
          ? 'api-notice api-notice--temporary'
          : 'api-notice api-notice--rejected'
      }
      role={isTemporary ? 'status' : 'alert'}
      aria-live={isTemporary ? 'polite' : 'assertive'}
    >
      <p className="api-notice-title">{error.title}</p>
      <p className="api-notice-message">{error.message}</p>
      <div className="api-notice-actions">
        {error.canCheckAvailability && onCheckAvailability && (
          <button
            type="button"
            className="api-notice-action"
            onClick={onCheckAvailability}
          >
            Check availability
          </button>
        )}
        {onDismiss && (
          <button
            type="button"
            className="api-notice-dismiss"
            onClick={onDismiss}
          >
            Dismiss
          </button>
        )}
      </div>
    </div>
  );
}
