import { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Copy,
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
import {
  FEATURE_DIM,
  FEATURE_SPEC_VERSION,
  HASH_SEED,
  extractFeatures,
  murmurHash3X86_32,
} from './ai/features';
import type { ModelBundle } from './ai/inference';

interface SampleMessage {
  label: string;
  text: string;
}

interface FeatureContribution {
  term: string;
  bucket: number;
  contribution: number;
}

interface LiveProof {
  tokenCount: number;
  distinctKeys: number;
  nonZeroBuckets: number;
  l2Norm: number;
  dotProduct: number;
  bias: number;
  logit: number;
  sigmoidCheck: number;
  topPositive: FeatureContribution[];
  topNegative: FeatureContribution[];
}

const FEATURED_FAKE_INTERNSHIP =
  'Congratulations! You are selected for a guaranteed remote software internship paying 45,000 per month. No interview required. Pay a refundable Rs 2,500 registration and ID card fee urgently today to confirm your offer letter.';

const SAMPLE_MESSAGES: SampleMessage[] = [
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
const TEXT_ENCODER = new TextEncoder();

function computeLiveProof(text: string, bundle: ModelBundle): LiveProof {
  const normalized = text.normalize('NFKC').toLowerCase();
  const tokens = normalized.match(/[a-z0-9]+/g) ?? [];
  const counts = new Map<string, number>();
  for (let i = 0; i < tokens.length; i += 1) {
    const uni = `w1:${tokens[i]}`;
    counts.set(uni, (counts.get(uni) ?? 0) + 1);
    if (i + 1 < tokens.length) {
      const bi = `w2:${tokens[i]} ${tokens[i + 1]}`;
      counts.set(bi, (counts.get(bi) ?? 0) + 1);
    }
  }

  const features = extractFeatures(text);
  let nonZeroBuckets = 0;
  let normSq = 0;
  let dotProduct = 0;
  for (let i = 0; i < FEATURE_DIM; i += 1) {
    const v = features[i];
    if (v !== 0) {
      nonZeroBuckets += 1;
    }
    normSq += v * v;
    dotProduct += v * bundle.weights.kernel[i];
  }

  const rawNorm = Math.sqrt(
    Array.from(counts.values()).reduce((sum, c) => {
      const tf = 1 + Math.log(c);
      return sum + tf * tf;
    }, 0),
  );
  // Use actual bucket-accumulated L2 norm to match extractFeatures exactly.
  const bucketAccum = new Float64Array(FEATURE_DIM);
  const keyInfo: Array<{ key: string; bucket: number; signedTf: number }> = [];
  for (const [key, count] of counts.entries()) {
    const hash = murmurHash3X86_32(TEXT_ENCODER.encode(key), HASH_SEED);
    const bucket = hash & 0x7ff;
    const sign = (hash & 1) === 0 ? 1 : -1;
    const signedTf = sign * (1 + Math.log(count));
    bucketAccum[bucket] += signedTf;
    keyInfo.push({ key, bucket, signedTf });
  }
  let exactNormSq = 0;
  for (let i = 0; i < FEATURE_DIM; i += 1) {
    exactNormSq += bucketAccum[i] * bucketAccum[i];
  }
  const exactNorm = exactNormSq > 0 ? Math.sqrt(exactNormSq) : rawNorm || 1;

  const contributions: FeatureContribution[] = keyInfo.map(({ key, bucket, signedTf }) => ({
    term: key.startsWith('w1:') ? key.slice(3) : key.slice(3),
    bucket,
    contribution: (signedTf / exactNorm) * bundle.weights.kernel[bucket],
  }));

  const topPositive = contributions
    .filter((c) => c.contribution > 0)
    .sort((a, b) => b.contribution - a.contribution)
    .slice(0, 5);
  const topNegative = contributions
    .filter((c) => c.contribution < 0)
    .sort((a, b) => a.contribution - b.contribution)
    .slice(0, 5);

  const bias = bundle.weights.bias;
  const logit = dotProduct + bias;
  const sigmoidCheck = 1 / (1 + Math.exp(-logit));

  return {
    tokenCount: tokens.length,
    distinctKeys: counts.size,
    nonZeroBuckets,
    l2Norm: Math.sqrt(normSq),
    dotProduct,
    bias,
    logit,
    sigmoidCheck,
    topPositive,
    topNegative,
  };
}

export default function App() {
  const runnerRef = useRef<HoaxprotektModelRunner | null>(null);
  const bundleRef = useRef<ModelBundle | null>(null);
  const [modelReady, setModelReady] = useState(false);
  const [modelSha256, setModelSha256] = useState<string | null>(null);
  const [modelMeta, setModelMeta] = useState<{
    round: number;
    threshold: number;
    createdBy: string;
  } | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [inputText, setInputText] = useState('');
  const [copied, setCopied] = useState(false);
  const [scanning, setScanning] = useState(false);
  const [result, setResult] = useState<ScanInferenceResult | null>(null);
  const [proof, setProof] = useState<LiveProof | null>(null);
  const [showProof, setShowProof] = useState(true);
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
        const rawBytes = await res.arrayBuffer();
        const digestBuffer = await crypto.subtle.digest('SHA-256', rawBytes);
        const shaHex = Array.from(new Uint8Array(digestBuffer))
          .map((b) => b.toString(16).padStart(2, '0'))
          .join('');
        const bundle = JSON.parse(new TextDecoder().decode(rawBytes));
        const validated = await runner.loadBundle(bundle);
        if (!active) return;
        bundleRef.current = validated;
        setModelSha256(shaHex);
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
    const bundle = bundleRef.current;
    if (!runner || !bundle || !modelReady) return;

    setScanError(null);
    setScanning(true);
    const start = performance.now();
    try {
      const inference = await runner.scanText(text);
      setResult(inference);
      setProof(computeLiveProof(text, bundle));
      setElapsedMs(Math.round(performance.now() - start));
    } catch (err) {
      setResult(null);
      setProof(null);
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

  async function handleCopyFeatured() {
    try {
      await navigator.clipboard.writeText(FEATURED_FAKE_INTERNSHIP);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setInputText(FEATURED_FAKE_INTERNSHIP);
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
            <strong>Try it yourself (Sample Fake Internship):</strong> Copy the suspicious offer
            below, paste it into the scanner, and click <strong>Scan Locally</strong> — or type
            any message of your own to inspect the live math underneath.
            <div className="fake-excerpt">{FEATURED_FAKE_INTERNSHIP}</div>
            <div className="challenge-actions">
              <button type="button" className="challenge-btn" onClick={() => void handleCopyFeatured()}>
                {copied ? <Check size={13} /> : <Copy size={13} />}
                {copied ? 'Copied!' : 'Copy Sample'}
              </button>
              <button
                type="button"
                className="challenge-btn"
                onClick={() => {
                  setInputText(FEATURED_FAKE_INTERNSHIP);
                  setScanError(null);
                  if (modelReady) void handleScan(FEATURED_FAKE_INTERNSHIP);
                }}
              >
                Load &amp; Scan Locally
              </button>
            </div>
          </div>

          <div className="samples-label">Or compare with other examples:</div>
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
            placeholder="Paste the fake internship text above — or any offer, course promotion, or email of your own — then click Scan Locally..."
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
                  setProof(null);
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

            {proof && (
              <>
                <button
                  type="button"
                  className="proof-toggle"
                  onClick={() => setShowProof((v) => !v)}
                >
                  <span>Under the Hood — Live Computation Proof (not hardcoded)</span>
                  {showProof ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                </button>

                {showProof && (
                  <div className="proof-panel">
                    <p className="proof-intro">
                      Every number below is computed live from your exact input text using{' '}
                      <strong>MurmurHash3 x86 32-bit</strong> (seed 0) and the verified Round 0
                      weights loaded in browser memory. Edit a single word above and click{' '}
                      <strong>Scan Locally</strong> to watch these values change.
                    </p>

                    <div className="proof-stats">
                      <div className="proof-stat">
                        <span className="proof-stat-label">Tokens / N-gram Keys</span>
                        <span className="proof-stat-value">
                          {proof.tokenCount} / {proof.distinctKeys}
                        </span>
                      </div>
                      <div className="proof-stat">
                        <span className="proof-stat-label">Active Buckets</span>
                        <span className="proof-stat-value">
                          {proof.nonZeroBuckets} / {FEATURE_DIM}
                        </span>
                      </div>
                      <div className="proof-stat">
                        <span className="proof-stat-label">L2 Norm</span>
                        <span className="proof-stat-value">{proof.l2Norm.toFixed(4)}</span>
                      </div>
                      <div className="proof-stat">
                        <span className="proof-stat-label">Dot Product (w · x)</span>
                        <span className="proof-stat-value">{proof.dotProduct.toFixed(4)}</span>
                      </div>
                      <div className="proof-stat">
                        <span className="proof-stat-label">Bias (b)</span>
                        <span className="proof-stat-value">{proof.bias.toFixed(4)}</span>
                      </div>
                      <div className="proof-stat">
                        <span className="proof-stat-label">Sigmoid σ(w·x + b)</span>
                        <span className="proof-stat-value">
                          {(proof.sigmoidCheck * 100).toFixed(2)}%
                        </span>
                      </div>
                    </div>

                    <div className="proof-columns">
                      <div className="proof-col">
                        <h4>Top Terms Pushing Score Up</h4>
                        <div className="chip-list">
                          {proof.topPositive.length > 0 ? (
                            proof.topPositive.map((item) => (
                              <div
                                key={`pos-${item.term}-${item.bucket}`}
                                className="contrib-row pos"
                              >
                                <span>
                                  “{item.term}” <small>(#{item.bucket})</small>
                                </span>
                                <span className="contrib-val pos">
                                  +{item.contribution.toFixed(3)}
                                </span>
                              </div>
                            ))
                          ) : (
                            <span style={{ color: '#737373' }}>None for this input</span>
                          )}
                        </div>
                      </div>

                      <div className="proof-col">
                        <h4>Top Terms Pushing Score Down</h4>
                        <div className="chip-list">
                          {proof.topNegative.length > 0 ? (
                            proof.topNegative.map((item) => (
                              <div
                                key={`neg-${item.term}-${item.bucket}`}
                                className="contrib-row"
                              >
                                <span>
                                  “{item.term}” <small>(#{item.bucket})</small>
                                </span>
                                <span className="contrib-val">
                                  {item.contribution.toFixed(3)}
                                </span>
                              </div>
                            ))
                          ) : (
                            <span style={{ color: '#737373' }}>None for this input</span>
                          )}
                        </div>
                      </div>
                    </div>

                    {modelSha256 && (
                      <div className="proof-hash">
                        <strong>Loaded Round 0 SHA-256 (computed live):</strong> {modelSha256}
                      </div>
                    )}
                  </div>
                )}
              </>
            )}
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

