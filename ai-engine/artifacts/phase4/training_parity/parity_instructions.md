# Hoaxprotekt Phase 4 — Python/Keras vs TensorFlow.js Training Parity Instructions (E3)

**For:** Member 3 (Kishan — Chrome Extension / TensorFlow.js)  
**Author:** Member 1 (AI/ML Engine)  
**Source Experiment:** Phase 3B `E3` (`50` examples, `batch_size=16`, `epochs=1`, `SGD`, `lr=0.01`)  
**Privacy:** This parity pack contains **no raw message text or personal information** — only numeric `hoaxprotekt-hash-v1` feature vectors (`50 × 2048`), binary labels (`50`), and Round 0 / E3 weights.

---

## 1. Deliverables & Integrity Hashes

| Artifact | Size (bytes) | SHA-256 |
| --- | ---: | --- |
| `training_parity_fixture.json` | `778,343` | `101a842dae8539a9d9e01de9730fb04464f670f4c97af5792602f1d653c57317` |
| `python_reference.py` | `6,835` | `4279a349fb0e6e1081b72103b3400e6ea0cc08c59388560534e3016f674b81d6` |
| Initial Round 0 bundle (`artifacts/phase2/model_bundle.json`) | `47,891` | `77515a3b75d59ba80d96d12e4df3cf21157581702f4ed13b9e514cd8805c9c8e` |
| Source E3 result (`artifacts/phase3b/local_training_experiments/experiment_50_batch16.json`) | `1,989` | `88c78f601934ac199124b4b3997137652be269d432e668aee27fd5eb37c9eb26` |

---

## 2. Python / Keras Reference Functions & Runtime Environment

**Reference implementation in repository:**
- `ai_engine/local_experiments.py`:
  - `_build_sgd_model_from_bundle(bundle, learning_rate=0.01)`
  - `_run_single_experiment(...)`
  - `stratified_subset_indices(all_labels, 50, seed=42)`
  - `weighted_binary_crossentropy_float64(y_true, y_prob, ORIGINAL_CLASS_WEIGHTS)`
- `ai_engine/model.py`:
  - `set_global_seed(42)` (`random.seed(42)`, `np.random.seed(42)`, `tf.keras.utils.set_random_seed(42)`, `tf.config.experimental.enable_op_determinism()`)
  - `load_bundle_into_model(bundle)`

**Minimal standalone script:** [`python_reference.py`](python_reference.py) (reproduces `E3` directly from `training_parity_fixture.json`).

**Exact software & numerical precision:**
- **Python:** `3.13.14`
- **TensorFlow / Keras:** `2.22.1` / `3.16.0`
- **NumPy:** `2.5.2`
- **Model weights & feature tensors:** `float32` (`Input("features", [50, 2048], float32)` → `Dense(1, activation="sigmoid", use_bias=True, name="logit")`, `2,049` parameters)
- **Full-subset weighted loss & movement metrics:** `float64` (predictions clipped to `[1e-7, 1 - 1e-7]`)

---

## 3. E3 Training Configuration & Exact Batch Ordering

| Parameter | Value |
| --- | --- |
| Subset size & split | `50` examples from approved `train.csv` (`47` Safe / label `0`, `3` Scam / label `1`) |
| `dataset.features` / `dataset.labels` | Preserved in **original stratified selection order** (`(50, 2048)` / `(50,)`) |
| Optimizer | `SGD`, `learning_rate = 0.01` (no momentum) |
| Loss | `binary_crossentropy` |
| Full-precision `class_weights` | `0` (Safe): `0.5295873689797002`, `1` (Scam): `8.949551569506726` |
| Epochs / Batch size | `1` epoch / `batch_size = 16`, `drop_remainder = False` → batches `[16, 16, 16, 2]` |
| Initial weighted loss (`float64`) | `0.020482794410469896` |
| Expected final weighted loss (`float64`) | `0.020480267331337357` |
| Expected Keras `fit()` weighted epoch loss | `0.020483853295445442` |
| Expected final bias | `-3.4875664710998535` (`\|Δb\| = 0.00010085105895996094`) |
| Expected kernel movement | `L2 = 0.0002715876830952243`, `max \|Δk\| = 5.340576171875e-05`, range `[-13.11573314666748, 9.03049087524414]` |

### Critical note on `shuffle` and batch ordering
In Python/Keras E3, `model.fit(..., shuffle=True)` uses Keras 3's `ArrayDataAdapter.get_tf_dataset()` (`tf.data.Dataset.shuffle` under `set_global_seed(42)`). **TensorFlow.js uses a different PRNG than `tf.data`**, so running `shuffle: true` in TF.js will produce a different batch order and diverge by **`1.580e-4` (kernel)** / **`2.420e-4` (bias)**.

To test exact arithmetic parity in TensorFlow.js:
1. Keep `fixture.dataset.features` and `fixture.dataset.labels` as the canonical unshuffled `(50, 2048)` / `(50,)` inputs for evaluating `initial_weighted_loss` and `final_weighted_loss`.
2. For `model.fit(...)`, reorder rows using `fixture.training_config.batch_ordering.flat_permutation` and pass **`shuffle: false`** with `batchSize: 16`, `epochs: 1`, and **`classWeight: { 0: 0.5295873689797002, 1: 8.949551569506726 }`**.
3. The resulting batches are `[16, 16, 16, 2]` (no dropped final partial batch).

---

## 4. TensorFlow.js Parity Verification Steps (Member 3)

```js
const cfg = fixture.training_config;
const perm = cfg.batch_ordering.flat_permutation;
const X_orig = fixture.dataset.features;
const y_orig = fixture.dataset.labels;
const X_ord = perm.map((i) => X_orig[i]);
const y_ord = perm.map((i) => y_orig[i]);

const model = tf.sequential();
model.add(tf.layers.dense({
  units: 1,
  activation: "sigmoid",
  useBias: true,
  inputShape: [fixture.model.feature_dim],
  name: "logit",
}));
const kInit = tf.tensor2d(fixture.model.initial_weights.kernel, [2048, 1], "float32");
const bInit = tf.tensor1d([fixture.model.initial_weights.bias], "float32");
model.layers[0].setWeights([kInit, bInit]);
kInit.dispose();
bInit.dispose();

model.compile({
  optimizer: tf.train.sgd(cfg.learning_rate),
  loss: "binaryCrossentropy",
});

// 1) Measure initial_weighted_loss on X_orig, y_orig (float64 JS Number math)
// 2) Train 1 epoch in exact E3 batch order:
const xOrd = tf.tensor2d(X_ord, [50, 2048], "float32");
const yOrd = tf.tensor2d(y_ord, [50, 1], "float32");
const history = await model.fit(xOrd, yOrd, {
  epochs: cfg.epochs,
  batchSize: cfg.batch_size,
  shuffle: false,
  classWeight: { 0: cfg.class_weights["0"], 1: cfg.class_weights["1"] },
  verbose: 0,
});
xOrd.dispose();
yOrd.dispose();

// 3) Measure final_weighted_loss on X_orig, y_orig and compare weights against fixture.expected.final_weights
```

---

## 5. Empirically Measured Parity Tolerance

**Recommended parity tolerance:** **`1e-5`** (maximum absolute difference across `final_weights.kernel[0..2047]`, `final_weights.bias`, `initial_weighted_loss`, and `final_weighted_loss`; `1e-6` is sufficient on Node CPU).

### Basis in actual measurements (not assumed)

| Comparison | `max \|Δkernel\|` | `L2(Δkernel)` | `\|Δbias\|` | `\|Δfinal_loss\|` |
| --- | ---: | ---: | ---: | ---: |
| Python `python_reference.py` (`shuffle=True, seed=42`) vs saved `E3` | `0.0` | `0.0` | `0.0` | `0.0` |
| Python `python_reference.py` (`shuffle=False` on `flat_permutation`) vs saved `E3` | `0.0` | `0.0` | `0.0` | `0.0` |
| `@tensorflow/tfjs@4.22.0` (Node `cpu` backend, `shuffle: false` on `flat_permutation`) vs saved `E3` | `1.863e-9` | `1.863e-9` | `0.0` | `1.089e-8` |
| **Negative control 1:** TF.js omitting `classWeight` | `8.359e-5` | — | `5.803e-4` | — |
| **Negative control 2:** Wrong batch/shuffle order (`shuffle=False` on unshuffled `X_orig`) | `1.580e-4` | `2.742e-4` | `2.420e-4` | — |

Why `1e-5`:
- It leaves ~`5,000×` headroom above the `1.863e-9` float32 ULP difference measured on Node CPU so browser WebGL/WASM backends do not flake from float32 reduction-order rounding.
- It stays **strictly tighter** than both real implementation bugs (`8.36e-5` / `5.80e-4` if `classWeight` is dropped or ignored, and `1.58e-4` / `2.42e-4` if batch ordering or partial-batch handling diverges).
- Also assert `final_weighted_loss < initial_weighted_loss` (`0.020480` < `0.020483`).

---

## 6. Reproducing Python Reference Locally

Run from `ai-engine/`:

```powershell
python artifacts/phase4/training_parity/python_reference.py
```

Both `shuffle=True, seed=42` and `shuffle=False` (pre-ordered `flat_permutation`) must report **`0.0`** difference on all weights and losses.
