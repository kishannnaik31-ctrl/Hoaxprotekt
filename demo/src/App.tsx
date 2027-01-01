import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  ExternalLink,
  Lock,
  Shield,
  ShieldCheck,
} from 'lucide-react';
import {
  HoaxprotektModelRunner,
  type ScanInferenceResult,
} from './ai/tfjsRuntime';
import { FEATURE_DIM, FEATURE_SPEC_VERSION } from './ai/features';

interface SampleMessage {
  label: string;
  text: string;
}

const SAMPLE_MESSAGES: SampleMessage[] = [
  {
    label: 'Scam Internship Fee',
    text: 'Congratulations! You are selected for a guaranteed remote software internship paying 45,000 per month. No interview required. Pay a refundable Rs 2,500 registration and ID card fee urgently today to confirm your offer letter.',
  },
  {
    label: 'Fake Certificate Internship',
    text: 'Exclusive paid internship certificate program! Guaranteed placement after 15 days. Pay Rs 1,500 processing fee today to claim your offer letter immediately. No interview needed.',
  },
  {
    label: 'Phishing Alert',
    text: 'URGENT: Your student bank account has been suspended. Click this link immediately and verify your OTP and password within 24 hours to avoid permanent closure.',
  },
  {
    label: 'Legitimate Campus Email',
    text: 'Reminder: The department seminar on distributed systems is scheduled for Thursday at 3:00 PM in Lecture Hall B. Slides will be posted on the official university portal after the session.',
  },
  {
    label: 'Legitimate Internship Notice',
    text: 'Applications are open for the summer engineering internship on our official careers portal. Shortlisted candidates will complete an online assessment and two technical interviews. There is no application fee.',
  },
];

const GITHUB_URL = 'https://github.com/kishannnaik31-ctrl/Hoaxprotekt';
const BACKEND_DOCS_URL = 'https://hoaxprotekt-backend.onrender.com/docs';

export default function App() {
  const runnerRef = useRef<HoaxprotektModelRunner | null>(null);
  const [modelReady, setModelReady] = useState(false);
  const [modelMeta, setModelMeta] = useState<{
    round: number;
    threshold: number;
    createdBy: string;
  } | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [inputText, setInputText] = useState(SAMPLE_MESSAGES[0].text);
  const [scanning, setScanning] = useState(false);
  const [result, setResult] = useState<ScanInferenceResult | null>(null);
  const [scanError, setScanError] = useState<string | null>(null);
  const [elapsedMs, setElapsedMs] = useState<number | null>(null);

  useEffect(() => {
    let active = true;
    const runner = new HoaxprotektModelRunner();
    runnerRef.current = runner;

    (async () => {
      try {
        const res = await fetch('./round0_model_bundle.json');
        if (!res.ok) {
          throw new Error(`Failed to load model bundle (HTTP ${res.status}).`);
        }
        const bundle = await res.json();
        const validated = await runner.loadBundle(bundle);
        if (!active) return;
        setModelMeta({
          round: validated.metadata.round,
          threshold: validated.threshold,
          createdBy: validated.metadata.created_by,
        });
        setModelReady(true);
      } catch (err) {
        if (!active) return;
        setLoadError(
          err instanceof Error
            ? err.message
            : 'Unable to initialize the local TensorFlow.js model.',
        );
      }
    })();

    return () => {
      active = false;
      runner.dispose();
    };
  }, []);

  async function handleScan(textOverride?: string) {
    const text = textOverride ?? inputText;
    const runner = runnerRef.current;
    if (!runner || !modelReady) return;

    setScanError(null);
    setScanning(true);
    const start = performance.now();
    try {
      const inference = await runner.scanText(text);
      setResult(inference);
      setElapsedMs(Math.round(performance.now() - start));
    } catch (err) {
      setResult(null);
      setScanError(
        err instanceof Error ? err.message : 'Local screening failed.',
      );
    } finally {
      setScanning(false);
    }
  }

  function handleSelectSample(sample: SampleMessage) {
    setInputText(sample.text);
    setScanError(null);
    if (modelReady) {
      void handleScan(sample.text);
    }
  }

  const pct = result ? Math.round(result.probability * 1000) / 10 : 0;
  const thresholdPct = result ? result.threshold * 100 : (modelMeta?.threshold ?? 0.22) * 100;
  const isFlagged = result?.label === 1;

  return (
    <div className="page">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">
              <Shield size={17} strokeWidth={2.2} />
            </div>
            <div>
              <div className="brand-name">Hoaxprotekt</div>
              <div className="brand-tag">Privacy-preserving student scam screening</div>
            </div>
          </div>
          <div className="topbar-links">
            <a className="nav-link" href={BACKEND_DOCS_URL} target="_blank" rel="noreferrer">
              Backend API <ExternalLink size={13} />
            </a>
            <a className="nav-link" href={GITHUB_URL} target="_blank" rel="noreferrer">
              GitHub <ExternalLink size={13} />
            </a>
          </div>
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <div className="eyebrow">
            <ShieldCheck size={14} /> Live In-Browser Round 0 Demo
          </div>
          <h1>Screen suspicious internships, jobs &amp; messages locally.</h1>
          <p>
            This web demo runs the exact same <strong>{FEATURE_SPEC_VERSION}</strong> MurmurHash3
            feature extractor and <strong>TensorFlow.js</strong> logistic-regression model used
            inside our Chrome MV3 extension. Nothing you type leaves this browser tab.
          </p>
        </section>

        {loadError && (
          <div className="error-box">
            <strong>Model load error:</strong> {loadError}
          </div>
        )}

        <section className="card">
          <div className="challenge-box">
            <strong>Test it yourself:</strong> Pick a fake internship example below, or paste your
            own suspicious internship offer, WhatsApp message, or real university email to see how
            the Round 0 model scores it live in your browser.
          </div>
          <div className="samples-label">Quick examples:</div>
          <div className="samples-row">
            {SAMPLE_MESSAGES.map((sample) => (
              <button
                key={sample.label}
                type="button"
                className="sample-btn"
                onClick={() => handleSelectSample(sample)}
              >
                {sample.label}
              </button>
            ))}
          </div>

          <textarea
            className="scanner-input"
            value={inputText}
            onChange={(e) => setInputText(e.target.value)}
            placeholder="Paste an internship offer, course promotion, recruitment message, or SMS to screen locally..."
          />

          <div className="actions-row">
            <span className="privacy-inline">
              <Lock size={13} /> 0 bytes transmitted — inference runs 100% locally in your browser.
            </span>
            <div className="btn-group">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => {
                  setInputText('');
                  setResult(null);
                  setScanError(null);
                }}
                disabled={scanning}
              >
                Clear
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={() => void handleScan()}
                disabled={!modelReady || scanning || inputText.trim().length === 0}
              >
                {!modelReady ? 'Loading Model...' : scanning ? 'Scanning...' : 'Scan Locally'}
              </button>
            </div>
          </div>
        </section>

        {scanError && (
          <div className="error-box">
            <strong>Scan error:</strong> {scanError}
          </div>
        )}

        {result && (
          <section className={`result-card ${isFlagged ? 'flagged' : ''}`}>
            <div className="result-header">
              <div>
                <div className="result-title-row">
                  {isFlagged ? (
                    <AlertTriangle size={20} color="#FF6A13" />
                  ) : (
                    <CheckCircle2 size={20} color="#0B0B0B" />
                  )}
                  <h2 className="result-title">
                    {isFlagged ? 'Potentially Suspicious' : 'Lower Risk Signal'}
                  </h2>
                </div>
                <p className="result-desc">
                  {isFlagged
                    ? `Score exceeds the bundle decision threshold (${result.threshold}). Treat as an automated screening signal — verify the sender through official institutional channels.`
                    : `Score is below the bundle decision threshold (${result.threshold}). Always double-check unexpected fees, links, or urgent requests before responding.`}
                </p>
              </div>
              <div className={`score-badge ${isFlagged ? 'flagged' : ''}`}>
                {pct.toFixed(1)}%
              </div>
            </div>

            <div className="meter-wrap" aria-label={`Scam probability ${pct.toFixed(1)}%`}>
              <div
                className={`meter-fill ${isFlagged ? 'flagged' : ''}`}
                style={{ width: `${Math.min(100, Math.max(0, pct))}%` }}
              />
              <div
                className="threshold-tick"
                style={{ left: `${thresholdPct}%` }}
                title={`Decision threshold: ${result.threshold}`}
              />
            </div>
            <div className="meter-legend">
              <span>0% (Lower risk)</span>
              <span>Threshold: {(result.threshold * 100).toFixed(0)}% ({result.threshold})</span>
              <span>100% (Higher risk)</span>
            </div>

            <div className="meta-grid">
              <div className="meta-item">
                <span className="meta-key">Model</span>
                <span className="meta-val">hoaxprotekt-logreg-v1</span>
              </div>
              <div className="meta-item">
                <span className="meta-key">Round</span>
                <span className="meta-val">Round {result.modelRound}</span>
              </div>
              <div className="meta-item">
                <span className="meta-key">Feature Spec</span>
                <span className="meta-val">{result.featureSpecVersion}</span>
              </div>
              <div className="meta-item">
                <span className="meta-key">Vector Dim</span>
                <span className="meta-val">{FEATURE_DIM} (float32)</span>
              </div>
              <div className="meta-item">
                <span className="meta-key">Inference Time</span>
                <span className="meta-val">{elapsedMs !== null ? `${elapsedMs} ms` : '—'}</span>
              </div>
              <div className="meta-item">
                <span className="meta-key">Data Sent Off-Device</span>
                <span className="meta-val">0 bytes</span>
              </div>
            </div>
          </section>
        )}

        <section className="info-grid">
          <div className="info-card">
            <h3>
              <Shield size={15} color="#FF6A13" /> Chrome MV3 Extension
            </h3>
            <p>
              Highlight suspicious text on any webpage, right-click, and choose{' '}
              <strong>Scan with Hoaxprotekt</strong>. The popup opens automatically with the
              local screening signal.
            </p>
          </div>
          <div className="info-card">
            <h3>
              <Cpu size={15} color="#FF6A13" /> Verified Parity (Python ↔ TF.js)
            </h3>
            <p>
              Local SGD training matches the Python/Keras reference within{' '}
              <strong>1.86e-9</strong> max kernel difference (recorded batch order). Deterministic
              V3 ordering passes CPU &amp; WASM checks.
            </p>
          </div>
          <div className="info-card">
            <h3>
              <Lock size={15} color="#FF6A13" /> Federated Backend (Render)
            </h3>
            <p>
              FastAPI + PostgreSQL backend deployed with hashed per-client tokens, strict 7-field
              update validation, and operator-only weighted FedAvg with rollback. Round 1 is gated
              pending independent client datasets.
            </p>
          </div>
        </section>

        <div className="status-bar">
          <span>
            <span className="dot" />
            {modelReady && modelMeta
              ? `Local Round ${modelMeta.round} model loaded (${modelMeta.createdBy}, threshold ${modelMeta.threshold})`
              : 'Initializing TensorFlow.js CPU model...'}
          </span>
          <span>
            Note: Automated screening demo — Round 0 model bundle bundled statically for instant
            offline/CORS-safe testing.
          </span>
        </div>
      </main>

      <footer className="footer">
        Hoaxprotekt — Built by Krupa (AI/ML), Keshav (Backend &amp; FedAvg), and Kishan (Chrome
        Extension).{' '}
        <a href={GITHUB_URL} target="_blank" rel="noreferrer">
          View source on GitHub
        </a>
        .
      </footer>
    </div>
  );
}
