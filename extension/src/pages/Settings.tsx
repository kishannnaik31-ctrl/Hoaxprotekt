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
                When local scanning is enabled in a future phase, selected text
                will be processed locally in your browser.
              </span>
            </li>
            <li>
              <span>
                Planned federated model updates share only model updates with the
                backend—never original messages or raw feature vectors.
              </span>
            </li>
          </ul>
          <p className="settings-note">
            Current build: interface foundation and context menu only. Automatic
            scanning, local inference, and federated updates are not yet active.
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
              <dt className="meta-key">Planned model</dt>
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
