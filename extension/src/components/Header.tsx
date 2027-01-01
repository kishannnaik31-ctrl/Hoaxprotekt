import { Settings, X } from 'lucide-react';
import { EXTENSION_META } from '../constants';

interface HeaderProps {
  isSettingsOpen: boolean;
  onNavigateHome: () => void;
  onToggleSettings: () => void;
}

export function Header({
  isSettingsOpen,
  onNavigateHome,
  onToggleSettings,
}: HeaderProps) {
  return (
    <header className="app-header">
      <button
        type="button"
        className="brand-button"
        onClick={onNavigateHome}
        aria-label="Hoaxprotekt dashboard"
      >
        <span className="brand-mark" aria-hidden="true">
          <svg
            width="22"
            height="24"
            viewBox="0 0 22 24"
            fill="none"
            xmlns="http://www.w3.org/2000/svg"
          >
            <path
              d="M11 1.25L2.25 4.75V11.35C2.25 16.65 6.02 20.89 11 22.6C15.98 20.89 19.75 16.65 19.75 11.35V4.75L11 1.25Z"
              stroke="#0B0B0B"
              strokeWidth="1.65"
              strokeLinejoin="miter"
            />
            <path
              d="M7.25 11.85L9.85 14.45L14.95 9.15"
              stroke="#FF6A13"
              strokeWidth="1.8"
              strokeLinecap="square"
              strokeLinejoin="miter"
            />
          </svg>
        </span>
        <span className="brand-text">
          <span className="brand-name">{EXTENSION_META.name}</span>
          <span className="brand-descriptor">{EXTENSION_META.descriptor}</span>
        </span>
      </button>

      <button
        type="button"
        className="header-action"
        onClick={onToggleSettings}
        aria-label={isSettingsOpen ? 'Close settings' : 'Open settings'}
        aria-pressed={isSettingsOpen}
        title={isSettingsOpen ? 'Close settings' : 'Settings'}
      >
        {isSettingsOpen ? (
          <X size={16} strokeWidth={1.75} aria-hidden="true" />
        ) : (
          <Settings size={16} strokeWidth={1.75} aria-hidden="true" />
        )}
      </button>
    </header>
  );
}
