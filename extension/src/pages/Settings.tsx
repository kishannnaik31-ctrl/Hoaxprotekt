import { useRef, useState, type ChangeEvent, type FormEvent } from 'react';
import { ArrowLeft, Check, RotateCcw, Trash2, Upload } from 'lucide-react';
import type { ClientConfigSummary } from '../api/clientConfig.ts';
import type {
  ModelCandidateSummary,
  ModelStatusSummary,
  PreviousModelSummary,
} from '../ai/scanService.ts';
import { EXTENSION_META } from '../constants';

interface SettingsProps {
  onClose: () => void;
  modelStatus: ModelStatusSummary | null;
  previousModel: PreviousModelSummary | null;
  modelCandidate: ModelCandidateSummary | null;
  candidateError: string | null;
  candidateBusy: boolean;
  onSaveCandidate: (bundle: unknown) => Promise<void>;
  onApproveCandidate: () => Promise<void>;
  onActivateCandidate: () => Promise<void>;
  onDiscardCandidate: () => Promise<void>;
  onRollbackModel: () => Promise<void>;
  clientConfig: ClientConfigSummary;
  clientConfigError: string | null;
  clientConfigBusy: boolean;
  onSaveClientCredentials: (
    clientId: string,
    clientToken: string,
  ) => Promise<boolean>;
  onClearClientCredentials: () => Promise<void>;
}

type ConfirmAction =
  | 'discard'
  | 'activate'
  | 'rollback'
  | 'clear_credentials'
  | null;

function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return iso;
  }
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function formatSourceLabel(
  source: ModelStatusSummary['source'],
): string {
  if (source === 'local_candidate') {
    return 'Local candidate';
  }
  if (source === 'rollback') {
    return 'Rolled back';
  }
  if (source === 'global') {
    return 'Global backend';
  }
  return 'Loaded';
}

export function Settings({
  onClose,
  modelStatus,
  previousModel,
  modelCandidate,
  candidateError,
  candidateBusy,
  onSaveCandidate,
  onApproveCandidate,
  onActivateCandidate,
  onDiscardCandidate,
  onRollbackModel,
  clientConfig,
  clientConfigError,
  clientConfigBusy,
  onSaveClientCredentials,
  onClearClientCredentials,
}: SettingsProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);
  const [confirmAction, setConfirmAction] = useState<ConfirmAction>(null);
  const [clientIdInput, setClientIdInput] = useState('');
  const [clientTokenInput, setClientTokenInput] = useState('');
  const [localConfigError, setLocalConfigError] = useState<string | null>(null);

  const displayedError = localError ?? candidateError;
  const displayedConfigError = localConfigError ?? clientConfigError;

  const handleUploadClick = () => {
    setLocalError(null);
    setConfirmAction(null);
    fileInputRef.current?.click();
  };

  const handleFileChange = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    // Reset input so re-selecting the same file triggers onChange again.
    event.target.value = '';

    if (!file) {
      return;
    }

    setLocalError(null);
    setConfirmAction(null);

    let parsed: unknown;
    try {
      const text = await file.text();
      parsed = JSON.parse(text) as unknown;
    } catch {
      setLocalError('Could not parse the selected file as valid JSON.');
      return;
    }

    await onSaveCandidate(parsed);
  };

  const handleApprove = async () => {
    setLocalError(null);
    setConfirmAction(null);
    await onApproveCandidate();
  };

  const handleConfirm = async (action: Exclude<ConfirmAction, null>) => {
    setLocalError(null);
    setLocalConfigError(null);
    setConfirmAction(null);
    if (action === 'discard') {
      await onDiscardCandidate();
      return;
    }
    if (action === 'activate') {
      await onActivateCandidate();
      return;
    }
    if (action === 'clear_credentials') {
      setClientIdInput('');
      setClientTokenInput('');
      await onClearClientCredentials();
      return;
    }
    await onRollbackModel();
  };

  const handleSaveCredentials = async (event: FormEvent) => {
    event.preventDefault();
    setLocalConfigError(null);
    setConfirmAction(null);

    const trimmedId = clientIdInput.trim();
    const trimmedToken = clientTokenInput.trim();
    if (!trimmedId || !trimmedToken) {
      setLocalConfigError('Enter both a client ID and a client bearer token.');
      return;
    }

    const ok = await onSaveClientCredentials(trimmedId, trimmedToken);
    // Clear token from React state immediately after submission.
    setClientTokenInput('');
    if (ok) {
      setClientIdInput('');
    }
  };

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
        <section className="settings-group" aria-labelledby="candidate-heading">
          <div className="candidate-header">
            <h2 id="candidate-heading" className="section-eyebrow">
              Model Candidate
            </h2>
            <button
              type="button"
              className="candidate-upload-btn"
              onClick={handleUploadClick}
              disabled={candidateBusy}
            >
              <Upload size={12} strokeWidth={1.75} aria-hidden="true" />
              <span>{candidateBusy ? 'Working…' : 'Upload JSON'}</span>
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".json,application/json"
              className="sr-only"
              onChange={(event) => void handleFileChange(event)}
              aria-label="Upload candidate model JSON bundle"
            />
          </div>

          {candidateBusy && (
            <p className="candidate-status-copy" role="status" aria-live="polite">
              Updating model state…
            </p>
          )}

          {displayedError && (
            <p className="candidate-error" role="alert">
              {displayedError}
            </p>
          )}

          {modelStatus?.loaded && (
            <div className="lifecycle-block">
              <div className="candidate-status-row">
                <span className="status-indicator status-indicator--ink" aria-hidden="true" />
                <span className="candidate-status-label">Active model</span>
                <span className="lifecycle-badge">
                  {formatSourceLabel(modelStatus.source)}
                </span>
              </div>
              <dl className="meta-table">
                <div className="meta-row">
                  <dt className="meta-key">Round</dt>
                  <dd className="meta-value meta-value--mono">
                    {modelStatus.round}
                  </dd>
                </div>
                <div className="meta-row">
                  <dt className="meta-key">Threshold</dt>
                  <dd className="meta-value meta-value--mono">
                    {modelStatus.threshold}
                  </dd>
                </div>
              </dl>
            </div>
          )}

          {previousModel && (
            <div className="lifecycle-block">
              <div className="candidate-status-row">
                <span className="candidate-status-label">Previous model</span>
                <span className="lifecycle-badge">
                  Round {previousModel.round} · {previousModel.createdBy}
                </span>
              </div>
              <div className="candidate-actions">
                {confirmAction === 'rollback' ? (
                  <>
                    <span className="candidate-confirm-text">
                      Restore round {previousModel.round}?
                    </span>
                    <button
                      type="button"
                      className="candidate-discard-confirm"
                      onClick={() => void handleConfirm('rollback')}
                      disabled={candidateBusy}
                    >
                      Confirm
                    </button>
                    <button
                      type="button"
                      className="candidate-cancel-btn"
                      onClick={() => setConfirmAction(null)}
                      disabled={candidateBusy}
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="candidate-discard-btn"
                    onClick={() => setConfirmAction('rollback')}
                    disabled={candidateBusy}
                  >
                    <RotateCcw size={12} strokeWidth={1.75} aria-hidden="true" />
                    <span>Roll back to previous model</span>
                  </button>
                )}
              </div>
            </div>
          )}

          {modelCandidate ? (
            <div className="candidate-details">
              <div className="candidate-status-row">
                <span className="status-indicator" aria-hidden="true" />
                <span className="candidate-status-label">
                  {modelCandidate.status === 'approved'
                    ? 'Approved'
                    : 'Pending review'}
                </span>
              </div>

              <dl className="meta-table">
                <div className="meta-row">
                  <dt className="meta-key">Round</dt>
                  <dd className="meta-value meta-value--mono">
                    {modelCandidate.round}
                  </dd>
                </div>
                <div className="meta-row">
                  <dt className="meta-key">Created by</dt>
                  <dd className="meta-value meta-value--mono">
                    {modelCandidate.createdBy}
                  </dd>
                </div>
                <div className="meta-row">
                  <dt className="meta-key">Threshold</dt>
                  <dd className="meta-value meta-value--mono">
                    {modelCandidate.threshold}
                  </dd>
                </div>
                <div className="meta-row">
                  <dt className="meta-key">Feature spec</dt>
                  <dd className="meta-value meta-value--mono">
                    {modelCandidate.featureSpecVersion}
                  </dd>
                </div>
                <div className="meta-row">
                  <dt className="meta-key">Submitted</dt>
                  <dd className="meta-value">
                    {formatTimestamp(modelCandidate.submittedAt)}
                  </dd>
                </div>
                {modelCandidate.approval && (
                  <>
                    <div className="meta-row">
                      <dt className="meta-key">Approved</dt>
                      <dd className="meta-value">
                        {formatTimestamp(modelCandidate.approval.approvedAt)}
                      </dd>
                    </div>
                    <div className="meta-row">
                      <dt className="meta-key">Model ID hash</dt>
                      <dd className="meta-value meta-value--mono">
                        {modelCandidate.approval.modelIdentity}
                      </dd>
                    </div>
                  </>
                )}
              </dl>

              <p className="candidate-note">
                Structural validation checks bundle format only and does not
                prove model quality or accuracy. Candidates are never approved
                or activated automatically.
              </p>

              <div className="candidate-actions candidate-actions--wrap">
                {confirmAction === 'activate' ? (
                  <>
                    <span className="candidate-confirm-text">
                      Activate approved model?
                    </span>
                    <button
                      type="button"
                      className="candidate-discard-confirm"
                      onClick={() => void handleConfirm('activate')}
                      disabled={candidateBusy}
                    >
                      Confirm
                    </button>
                    <button
                      type="button"
                      className="candidate-cancel-btn"
                      onClick={() => setConfirmAction(null)}
                      disabled={candidateBusy}
                    >
                      Cancel
                    </button>
                  </>
                ) : confirmAction === 'discard' ? (
                  <>
                    <span className="candidate-confirm-text">
                      Discard this candidate?
                    </span>
                    <button
                      type="button"
                      className="candidate-discard-confirm"
                      onClick={() => void handleConfirm('discard')}
                      disabled={candidateBusy}
                    >
                      Confirm
                    </button>
                    <button
                      type="button"
                      className="candidate-cancel-btn"
                      onClick={() => setConfirmAction(null)}
                      disabled={candidateBusy}
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <>
                    {modelCandidate.status === 'pending_review' ? (
                      <button
                        type="button"
                        className="candidate-primary-btn"
                        onClick={() => void handleApprove()}
                        disabled={candidateBusy}
                      >
                        <Check size={12} strokeWidth={2} aria-hidden="true" />
                        <span>Approve candidate</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        className="candidate-primary-btn"
                        onClick={() => setConfirmAction('activate')}
                        disabled={candidateBusy}
                      >
                        <Check size={12} strokeWidth={2} aria-hidden="true" />
                        <span>Activate approved model</span>
                      </button>
                    )}

                    <button
                      type="button"
                      className="candidate-discard-btn"
                      onClick={() => setConfirmAction('discard')}
                      disabled={candidateBusy}
                    >
                      <Trash2 size={12} strokeWidth={1.75} aria-hidden="true" />
                      <span>Discard candidate</span>
                    </button>
                  </>
                )}
              </div>
            </div>
          ) : (
            <p className="settings-copy">
              No candidate model stored. Upload a canonical{' '}
              <span className="meta-value--mono">.json</span> bundle to review,
              approve, and explicitly activate it.
            </p>
          )}
        </section>

        <section className="settings-group" aria-labelledby="client-config-heading">
          <div className="candidate-header">
            <h2 id="client-config-heading" className="section-eyebrow">
              Federated Client
            </h2>
            {clientConfig.configured && (
              <span className="lifecycle-badge">{clientConfig.clientId}</span>
            )}
          </div>

          <div className="candidate-status-row">
            <span
              className={
                clientConfig.configured
                  ? 'status-indicator'
                  : 'status-indicator status-indicator--ink'
              }
              aria-hidden="true"
            />
            <span className="candidate-status-label">
              {clientConfig.configured ? 'Configured' : 'Not configured'}
            </span>
          </div>

          {displayedConfigError && (
            <p className="candidate-error" role="alert">
              {displayedConfigError}
            </p>
          )}

          <form
            className="client-config-form"
            onSubmit={(event) => void handleSaveCredentials(event)}
          >
            <label className="client-field">
              <span className="client-field-label">Assigned Client ID</span>
              <input
                type="text"
                className="client-input"
                placeholder="client-1, client-2, or client-3"
                value={clientIdInput}
                onChange={(event) => setClientIdInput(event.target.value)}
                autoComplete="off"
                spellCheck={false}
                maxLength={64}
                disabled={clientConfigBusy}
              />
            </label>

            <label className="client-field">
              <span className="client-field-label">Client Bearer Token</span>
              <input
                type="password"
                className="client-input"
                placeholder={
                  clientConfig.configured
                    ? 'Enter new token to update'
                    : 'Paste assigned token'
                }
                value={clientTokenInput}
                onChange={(event) => setClientTokenInput(event.target.value)}
                autoComplete="off"
                spellCheck={false}
                disabled={clientConfigBusy}
              />
            </label>

            <div className="candidate-actions candidate-actions--wrap">
              <button
                type="submit"
                className="candidate-primary-btn"
                disabled={clientConfigBusy}
              >
                <span>
                  {clientConfigBusy
                    ? 'Saving…'
                    : clientConfig.configured
                      ? 'Update credentials'
                      : 'Save credentials'}
                </span>
              </button>

              {clientConfig.configured &&
                (confirmAction === 'clear_credentials' ? (
                  <>
                    <span className="candidate-confirm-text">Clear saved?</span>
                    <button
                      type="button"
                      className="candidate-discard-confirm"
                      onClick={() => void handleConfirm('clear_credentials')}
                      disabled={clientConfigBusy}
                    >
                      Confirm
                    </button>
                    <button
                      type="button"
                      className="candidate-cancel-btn"
                      onClick={() => setConfirmAction(null)}
                      disabled={clientConfigBusy}
                    >
                      Cancel
                    </button>
                  </>
                ) : (
                  <button
                    type="button"
                    className="candidate-discard-btn"
                    onClick={() => setConfirmAction('clear_credentials')}
                    disabled={clientConfigBusy}
                  >
                    <Trash2 size={12} strokeWidth={1.75} aria-hidden="true" />
                    <span>Clear credentials</span>
                  </button>
                ))}
            </div>
          </form>

          <p className="candidate-note">
            Saved in <code>chrome.storage.local</code>, which is{' '}
            <strong>not</strong> encrypted credential-vault storage. The saved
            token is never displayed or logged. Production update submissions
            remain disabled until explicit team approval.
          </p>
        </section>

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
                worker and caches the validated model bundle locally. Locally
                activated models are never silently overwritten by a global
                refresh.
              </span>
            </li>
          </ul>
          <p className="settings-note">
            Current build: manual context-menu scanning, local feature
            extraction, TensorFlow.js inference, screening results, local scan
            history, global model download, and explicit candidate approval,
            activation, and rollback are active. Automatic scanning and
            on-device federated update submission are not yet active (the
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
