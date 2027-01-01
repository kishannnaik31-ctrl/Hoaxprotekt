# Hoaxprotekt

**Privacy-preserving, AI-powered scam detection for students** — built as a Chrome Extension (Manifest V3) backed by a secured FastAPI + PostgreSQL federated learning backend.

Hoaxprotekt helps students screen suspicious internships, job offers, courses, certification claims, and phishing messages **directly inside the browser**, without sending raw message text off their device.

---

## Live Links

- **Live Browser Demo:** https://kishannnaik31-ctrl.github.io/Hoaxprotekt/ *(try fake internship detection + inspect live MurmurHash3 & TF.js math with 0 bytes sent off-device)*
- **Live Backend API (Swagger):** https://hoaxprotekt-backend.onrender.com/docs
- **API Base URL:** `https://hoaxprotekt-backend.onrender.com`
- **Active Global Model:** `hoaxprotekt-logreg-v1` (Round `0`)
- **Feature Spec:** `hoaxprotekt-hash-v1` (`2048`-dim float32, MurmurHash3 x86 32-bit, seed `0`)
- **Classification Threshold:** `0.22` (read dynamically from the validated model bundle)
- **Round 0 Bundle SHA-256:** `77515a3b75d59ba80d96d12e4df3cf21157581702f4ed13b9e514cd8805c9c8e`

---

## How It Works

1. **Select suspicious text** on any webpage.
2. **Right-click → "Scan with Hoaxprotekt".**
3. The extension extracts `hoaxprotekt-hash-v1` features **locally** and runs TensorFlow.js logistic-regression inference (`cpu` backend).
4. The popup opens automatically with the screening signal and saves only a **local summary** — raw selected text is never stored in history or sent to the backend.
5. For future collaborative updates, clients submit only validated model parameters (`2048` kernel weights + `1` bias + metadata) under a strict 7-field contract (`HTTP 202` queued), while operator-only weighted FedAvg handles aggregation.

```
Chrome Extension (MV3 + React + TF.js)
   │  • Local feature extraction (hoaxprotekt-hash-v1)
   │  • Local inference (Round 0) & E4 model lifecycle
   │  • Federated SGD V2 trainer (local-only, submission gated)
   ▼
FastAPI Backend (Render) + PostgreSQL
   │  • GET  /model/version, /model/current, /federated/status
   │  • POST /federated/update   (client auth, 7-field schema, HTTP 202 queued)
   │  • POST /federated/aggregate (operator-only weighted FedAvg + rollback)
   ▼
AI Engine (Python / TensorFlow / Keras)
      • Dataset cleaning (spam ≠ scam policy)
      • Local client-update generator (simulate / csv / client)
      • Python ↔ TypeScript parity verification (V2 & V3)
```

---

## Team & Verified Progress

| Member | Track | Verified Highlights |
|---|---|---|
| **Member 1 — Krupa** | AI/ML Engine & Parity | Connected 4 public datasets (`EMSCAD`: `15,879` cleaned; `Mendeley SMS Phishing`: `5,396` cleaned); enforced *spam ≠ scam* handling; built `local_client.py` (`simulate`, `csv`, `client`) + validator; `291` AI-engine tests passed; verified V2 parity & isolated V3 deterministic batch ordering (`hoaxprotekt-fisher-yates-xorshift32-v1`). |
| **Member 2 — Keshav** | Backend, Security & FedAvg | Deployed FastAPI + PostgreSQL on Render with health checks & auto-deploy disabled; separate client/operator auth with hashed per-client tokens (`client-1/2/3`), rate/size limits & round conflict guards (`409`); weighted FedAvg (`float64 → float32`) with transactional rollback; PostgreSQL backup, SHA-256 & local restore rehearsal verified. |
| **Member 3 — Kishan** | Chrome Extension (MV3) | Built React + TypeScript + Vite popup & context-menu scanner; integrated verbatim `hoaxprotekt-hash-v1` extractor & TF.js inference; verified active Chrome model matches Round 0 **bit-for-bit** (`max diff = 0`); implemented E4 lifecycle (`pending_review → approved → active` + rollback), API error contract & client config UI; built V2 Federated SGD trainer (`62` tests, typecheck & build passing); completed V3 integration readiness audit. |

---

## Key Technical Verification

- **V2 Cross-Runtime Parity (recorded batch order, Python/Keras vs. Node/TF.js `4.22.0`):**
  - Max kernel difference: `1.8626e-9`
  - Bias difference: `0`
  - Initial loss difference: `9.3272e-10`
  - Final loss difference: `1.0886e-8`
  - Tolerance: `1e-5` (**PASSED**)
- **V3 Deterministic Batch Ordering (`hoaxprotekt-fisher-yates-xorshift32-v1`, isolated verification workspace):**
  - Solves the V2 fresh-shuffle discrepancy (`1.99e-5` kernel / `6.94e-5` bias) using unsigned `xorshift32`, rejection sampling, and descending Fisher–Yates shuffling.
  - Python V3 (`31` passed), Node V3 (`6` passed), Chrome **CPU** and **WASM** passed for both `50` and `1,000` examples.
  - *50-example:* kernel diff `0`, bias diff `0`, max probability diff `~5.33e-8`.
  - *1,000-example:* kernel diff `~1.86e-9`, bias diff `~2.38e-7`, max probability diff `~1.86e-7`.

---

## Privacy & Security

- Raw webpage text is **never** sent to the backend or stored in scan history.
- Update payloads contain **only** model parameters and metadata — no messages, labels, feature vectors, or credentials.
- Client tokens are never hardcoded or committed; backend stores token hashes bound to individual client IDs (`client-1`, `client-2`, `client-3`).
- `POST /federated/aggregate` is operator-only and never exposed to the extension.

---

## Current Scope & Known Limitations

- **No production Round 1 yet (intentional):** `0` live federated updates submitted and `0` production aggregations run; gated pending final V3 extension integration, 3 independent client datasets, and a fresh post-security DB backup.
- **V3 extension integration pending:** V3 is verified in an isolated harness and audited for integration, but not yet wired into the production extension training path alongside frozen V2 / E3 / E4.
- **Chrome WebGL 50-example caveat:** `fitEpochWeightedLoss` differed by `1.3649e-5` (slightly above `1e-5`), while weights, bias, probabilities, labels, and 1,000-example WebGL all passed. Chrome MV3 service workers run on CPU, where both 50 and 1,000 passed.
- **Independent client datasets pending:** Current `client-2` CSV smoke test uses shared approved data to verify workflow only, not independent real-world client provenance.

---

## Running the Chrome Extension Locally

```bash
cd extension
npm ci
npm run build
```

1. Open `chrome://extensions` in Chrome.
2. Enable **Developer mode**.
3. Click **Load unpacked** and select `extension/dist`.
4. Select text on any webpage → right-click → **Scan with Hoaxprotekt**.

### Run Extension Tests

```bash
cd extension
npm test
```

---

## Branch Structure

- `main` — integration branch
- `feature/ai-engine` — AI engine, dataset processing, local client generator, parity checks (Member 1)
- `feature/chrome-extension` — Chrome MV3 extension, TF.js inference, E4 lifecycle, Federated SGD V2 (Member 3)

