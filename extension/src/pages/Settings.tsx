import { ArrowLeft } from 'lucide-react';
import { EXTENSION_META } from '../constants';

interface SettingsProps {
  onClose: () => void;
}

export function Settings({ onClose }: SettingsProps) {
  return (
    <div className="page">
      <header className="page-header">
        <div>
          <h1 className="editorial-heading page-title">Settings &amp; Privacy</h1>
          <p className="page-subtitle">
            Extension details and privacy architecture.
          </p>
        </div>
        <button
          type="button"
          className="text-link"
          onClick={onClose}
          aria-label="Return to previous view"
        >
          <ArrowLeft size={13} strokeWidth={1.75} aria-hidden="true" />
          <span>Back</span>
        </button>
      </header>

      <div className="page-body">
        <section className="settings-group" aria-labelledby="about-heading">
          <h2 id="about-heading" className="section-eyebrow">
            About Hoaxprotekt
          </h2>
          <p className="settings-copy">
            Hoaxprotekt is a privacy-preserving Chrome extension designed to help
            students evaluate potentially fraudulent internships, recruitment
            offers, courses, training programmes, and certification claims.
          </p>
        </section>

        <section className="settings-group" aria-labelledby="privacy-heading">
          <h2 id="privacy-heading" className="section-eyebrow">
            Privacy
          </h2>
          <ul className="settings-list">
            <li>
              <span>
                Selected text is processed locally in your browser using
                on-device feature extraction and TensorFlow.js inference. Raw
                text is never sent to the backend or stored in scan history.
              </span>
            </li>
            <li>
              <span>
                Local scan history stores screening summaries only (probability,
                threshold, round, domain, and timestamp) in browser storage on
                this device.
              </span>
            </li>
            <li>
              <span>
                Global model download uses HTTPS from the background service
                worker and caches the validated model bundle locally.
              </span>
            </li>
          </ul>
          <p className="settings-note">
            Current build: manual context-menu scanning, local feature
            extraction, TensorFlow.js inference, screening results, local scan
            history, and global model download are active. Automatic scanning
            and on-device federated update submission are not yet active (the
            federated update API client is implemented and unit-tested only).
          </p>
        </section>

        <section className="settings-group" aria-labelledby="version-heading">
          <h2 id="version-heading" className="section-eyebrow">
            Extension Information
          </h2>
          <dl className="meta-table">
            <div className="meta-row">
              <dt className="meta-key">Version</dt>
              <dd className="meta-value meta-value--mono">
                {EXTENSION_META.version}
              </dd>
            </div>
            <div className="meta-row">
              <dt className="meta-key">Manifest</dt>
              <dd className="meta-value meta-value--mono">V3</dd>
            </div>
            <div className="meta-row">
              <dt className="meta-key">Model ID</dt>
              <dd className="meta-value meta-value--mono">
                {EXTENSION_META.modelId}
              </dd>
            </div>
            <div className="meta-row">
              <dt className="meta-key">Feature spec</dt>
              <dd className="meta-value meta-value--mono">
                {EXTENSION_META.featureSpec}
              </dd>
            </div>
          </dl>
        </section>
      </div>
    </div>
  );
}
