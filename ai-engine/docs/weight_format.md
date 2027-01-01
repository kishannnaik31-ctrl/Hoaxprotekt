# Hoaxprotekt Weight Format & FedAvg Contract (Proposed, Phase 0)

> **Status (Phase 2 update):** this canonical bundle contract is implemented and tested
> in Python (`ai_engine/bundle.py`, `ai_engine/model.py`) and in the isolated TypeScript
> client reference (`client/inference.ts`). No real trained weights have been exported
> yet because dataset-review approval is not recorded (`docs/dataset_approval.json` is
> `approved: false`); export/reload/inference were verified with deterministic synthetic
> bundle fixtures only. The FedAvg section remains a contract for the backend and is not
> implemented or tested here. The feature definition is in
> [`model_spec.md`](model_spec.md).

## 1. Canonical model bundle (JSON)

A trained or aggregated model is stored and transported as a single UTF-8 JSON object:

```json
{
  "format": "hoaxprotekt.linear-model",
  "format_version": 1,
  "model_type": "logistic_regression",
  "feature_spec_version": "hoaxprotekt-hash-v1",
  "feature_dim": 2048,
  "dtype": "float32",
  "threshold": 0.5,
  "weights": {
    "kernel": [0.0, "... exactly 2048 numbers, bucket order 0..2047 ..."],
    "bias": 0.0
  },
  "metadata": {
    "round": 0,
    "created_by": "training",
    "notes": ""
  }
}
```

`threshold` is tuned on validation only; `0.5` is the placeholder default in the
contract and in `build_bundle` when no threshold is supplied. No separate model-version
field is added: `format_version`, `feature_spec_version` and `metadata.round` together
identify the contract and model lineage.

| Field | Type | Required | Rules |
| --- | --- | --- | --- |
| `format` | string | yes | Must equal `"hoaxprotekt.linear-model"`. |
| `format_version` | integer | yes | `1` for this specification. |
| `model_type` | string | yes | `"logistic_regression"`. |
| `feature_spec_version` | string | yes | `"hoaxprotekt-hash-v1"` for the current extractor. |
| `feature_dim` | integer | yes | `2048`; must equal the length of `weights.kernel`. |
| `dtype` | string | yes | `"float32"` (values are serialised as JSON numbers and interpreted as IEEE-754 float32 after parsing). |
| `threshold` | number | yes | Decision threshold in `(0, 1)`; default `0.5`. |
| `weights.kernel` | array of 2048 numbers | yes | Index `i` corresponds to feature bucket `i`; all values must be finite. |
| `weights.bias` | number | yes | Finite scalar. |
| `metadata` | object | yes | Free-form, small, non-sensitive metadata; see below. |

### Metadata (recommended fields)

| Field | Meaning |
| --- | --- |
| `round` | `0` for the initial model trained on the central dataset; `1, 2, …` for FedAvg rounds. |
| `created_by` | `"training"` or `"fedavg"`. |
| `notes` | Optional short text; must never contain user messages or personal data. |

Do not put raw text, user identifiers, email addresses or dataset rows into `metadata`.

### Invariants (validated on load and on every server update)

1. `format == "hoaxprotekt.linear-model"` and `format_version == 1`.
2. `feature_dim == 2048` and `feature_spec_version == "hoaxprotekt-hash-v1"`.
3. `len(weights.kernel) == feature_dim`; exactly one scalar `weights.bias`.
4. Every weight is a finite number (no `NaN`, `Infinity`, strings or `null`).
5. `0 < threshold < 1`.
6. Unknown top-level fields and unknown `weights` fields are rejected by the reference
   validators; a mismatch in `feature_spec_version` or `feature_dim` is rejected, never
   coerced. Malformed JSON, non-finite numbers (`NaN`, `Infinity`, `-Infinity`), booleans
   or strings where weights are expected, wrong weight counts, and invalid thresholds are
   also rejected. The Python JSON reader additionally rejects duplicate object keys.
   `-0.0` is normalised to positive `0.0`.

### Inference semantics

Given feature vector `x` (float32, length 2048):

```text
z = sum_{i=0}^{2047} kernel[i] * x[i] + bias
p = 1 / (1 + exp(-z))
label = 1 if p >= threshold else 0
```

Compute with float32 tensors in TensorFlow.js (or accumulate in float64 and round to
float32) and compare against the reference implementation with tolerance `1e-5` on `p`.
Consumers must not compare `p == threshold` exactly; the threshold comparison above is
the only decision rule. Model output must be treated as a screening signal, not proof.

## 2. Mapping to Keras

The model is built as:

```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(2048,), dtype="float32", name="features"),
    tf.keras.layers.Dense(1, activation="sigmoid", use_bias=True, name="logit"),
])
```

`model.get_weights()` returns:

| Keras tensor | Shape | Bundle field |
| --- | --- | --- |
| `kernel` | `(2048, 1)` | `weights.kernel` = first column flattened to 2048 numbers, index 0..2047 |
| `bias` | `(1,)` | `weights.bias` = `bias[0]` as a scalar |

Export code (`ai_engine/model.py:export_weights_to_bundle` and
`ai_engine/bundle.py:build_bundle`) writes positive zero as `0.0`, rejects non-finite
values and values outside float32 range, and sets `feature_spec_version` from the feature
extractor constant. `validate_bundle` returns a deep copy so callers cannot mutate shared
state; `serialize_bundle` / `save_bundle` use strict JSON (`allow_nan=False`, UTF-8, LF,
trailing newline). Import code (`load_bundle_into_model` / `load_bundle_for_inference`)
reshapes `kernel` back to `(2048, 1)` and `bias` to `(1,)` before
`model.set_weights([...])`.

## 3. TensorFlow.js loading (illustrative)

```js
// `bundle` is the parsed JSON model bundle.
function buildModel(bundle) {
  if (bundle.format !== "hoaxprotekt.linear-model" || bundle.format_version !== 1) {
    throw new Error("Unsupported model bundle");
  }
  if (bundle.feature_dim !== 2048 || bundle.feature_spec_version !== "hoaxprotekt-hash-v1") {
    throw new Error("Feature spec mismatch");
  }
  if (!Array.isArray(bundle.weights.kernel) || bundle.weights.kernel.length !== bundle.feature_dim) {
    throw new Error("Invalid kernel length");
  }
  const model = tf.sequential();
  model.add(tf.layers.dense({
    units: 1,
    activation: "sigmoid",
    useBias: true,
    inputShape: [bundle.feature_dim],
  }));
  const kernel = tf.tensor2d(bundle.weights.kernel, [bundle.feature_dim, 1], "float32");
  const bias = tf.tensor1d([bundle.weights.bias], "float32");
  model.layers[0].setWeights([kernel, bias]);
  kernel.dispose();
  bias.dispose();
  return model;
}
```

Inference with the feature vector from `hoaxprotekt-hash-v1` (computed locally):

```js
const input = tf.tensor2d([features], [1, 2048], "float32");
const probability = (await model.predict(input).data())[0];
input.dispose();
```

The snippet is illustrative; the extension team pins the exact TensorFlow.js version and
bundling. The isolated client reference in `client/` pins `@tensorflow/tfjs@4.22.0` as a
dev dependency, validates parsed bundles with `client/inference.ts`, and verifies
Python -> pure JS -> TensorFlow.js probabilities agree within `1e-5` on synthetic golden
vectors (`client/tests/tfjs_inference.test.ts`). The actual Chrome extension is not in
this repository and has not been integration-tested.

## 4. FedAvg exchange protocol (proposed)

### 4.1 Client update payload

Each client computes local parameters (via local training or fine-tuning on the current
global bundle) and sends **only weights and counts**:

```json
{
  "round": 3,
  "client_id": "anonymous-device-id",
  "num_examples": 120,
  "feature_spec_version": "hoaxprotekt-hash-v1",
  "format_version": 1,
  "weights": {
    "kernel": ["... 2048 finite numbers ..."],
    "bias": 0.042
  }
}
```

| Field | Rules |
| --- | --- |
| `round` | Integer `>= 0`; must match the round the server is currently aggregating. |
| `client_id` | Opaque pseudonymous identifier chosen by the client/backend; not a message or email. |
| `num_examples` | Positive integer: number of local examples the update was computed from. Used as the FedAvg weight. |
| `feature_spec_version`, `format_version` | Must match the current global model; otherwise reject the update. |
| `weights.kernel`, `weights.bias` | Same lengths, finiteness rules and ordering as the model bundle. |

Payloads must never contain raw messages, feature vectors, labels, dataset rows, file paths
or credentials.

### 4.2 Aggregation rule

For a set of accepted client updates `k = 1..K` with local parameters
`w_k = (kernel_k, bias_k)` and `n_k = num_examples`, with `N = sum(n_k)`:

```text
kernel_global[i] = sum_k (n_k / N) * kernel_k[i]     for i = 0..2047
bias_global      = sum_k (n_k / N) * bias_k
```

- Reject the round if `N == 0`, if any update fails validation, or if the set of
  `feature_spec_version` values is not uniform.
- Perform the weighted average in float64, then cast the resulting kernel and bias to
  float32 before publishing the new model bundle.
- Return the aggregated result as a complete model bundle with
  `metadata.created_by = "fedavg"`, `metadata.round = round`, and the unchanged
  `feature_spec_version`, `feature_dim`, `dtype` and `threshold` (the threshold is carried
  over from the previous global bundle unless a deliberate, separately documented
  recalibration step changes it).
- All arithmetic should be deterministic given the same set of updates, for example by
  summing in ascending `client_id` order. The Python aggregation helper referenced by
  this contract has **not** been implemented in this phase; FastAPI/backend code is not
  present in this repository, so federated learning readiness is blocked/not tested.
- Edge cases: a single client update yields that client's weights (subject to float32
  rounding); duplicate `client_id` submissions within a round must be rejected or
  de-duplicated by the backend; `num_examples` must be `> 0`.

### 4.3 Proposed FastAPI interaction (owned by the backend)

The backend team owns the actual routes and authentication. The AI engine expects the
equivalent of:

1. `GET` current global model bundle → extension loads it into TensorFlow.js.
2. `POST` client update payload for a round → validated, stored, aggregated with FedAvg
   when the round closes, and the resulting bundle is published.
3. `GET` the published global bundle for the next round.

Requests are JSON, validated against the schema above. All endpoints must use HTTPS.
Authentication/authorisation, rate limiting, payload size limits and storage retention are
backend responsibilities.

### 4.4 Threat-model notes and future work (not implemented)

- FedAvg reveals client weight updates to the server. Weight updates can leak information
  about the local data in some settings. Future work: secure aggregation and/or
  differential privacy on updates; neither is part of v1.
- A malicious client can submit malformed or adversarial updates. The server must enforce
  the validation rules above and may add robust aggregation (for example, clipping or
  coordinate-wise median) in a later version.
- No raw user messages or feature vectors are part of this protocol by design.
- This format has no built-in signature or checksum yet; rely on TLS and backend
  authentication, or add an integrity field in a future `format_version`.

## 5. Versioning

| Change | Required action |
| --- | --- |
| Feature algorithm, tokenisation, hashing or dimension changes | Bump `feature_spec_version` and retrain; reject cross-version use. |
| New field semantics or encoding in the bundle | Bump `format_version`. |
| Threshold-only recalibration | Keep format, update `threshold`, record the reason in `metadata.notes`. |
| Model architecture change (beyond this linear model) | New `format` / `model_type` and a new contract document; do not overload v1. |
