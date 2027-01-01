"""Phase 3B controlled local-training experiments from the Round 0 model.

Runs six independent 1-epoch SGD experiments (sizes 10/50/200 x batch sizes
16/32) starting from the exact trained Round 0 canonical bundle weights, using
only the approved Phase 1 training split and the original Round 0 class weights.

Does not modify the Round 0 bundle, training pipeline, architecture, feature
extraction, bundle schema, or decision threshold.  Outputs never include raw
training messages or personal data.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .approval import DEFAULT_APPROVAL_PATH, require_dataset_approval, sha256_file
from .bundle import load_bundle, predict_probability_matrix, validate_bundle
from .datasets import read_processed_csv, verify_processed_dataset
from .errors import TrainingError
from .features import FEATURE_DIM, FEATURE_SPEC_VERSION, extract_feature_matrix
from .model import (
    EXPECTED_PARAMETER_COUNT,
    assert_model_architecture,
    load_bundle_into_model,
    set_global_seed,
    tensorflow_available,
)

EXPECTED_ROUND0_BUNDLE_SHA256 = (
    "77515a3b75d59ba80d96d12e4df3cf21157581702f4ed13b9e514cd8805c9c8e"
)
ROUND0_BUNDLE_PATH = Path("artifacts/phase2/model_bundle.json")
DEFAULT_OUTPUT_DIR = Path("artifacts/phase3b/local_training_experiments")
DEFAULT_DATASET_DIR = Path("dataset/processed/merged")

# Exact full-precision original Round 0 class weights from artifacts/phase2/training_report.json.
ORIGINAL_CLASS_WEIGHTS: dict[int, float] = {
    0: 0.5295873689797002,
    1: 8.949551569506726,
}

LOCAL_OPTIMIZER = "SGD"
LOCAL_LEARNING_RATE = 0.01
LOCAL_EPOCHS = 1
LOCAL_SEED = 42
WEIGHT_DTYPE = "float32"
ABS_THRESHOLD_CHECK = 100.0


@dataclass(frozen=True)
class ExperimentSpec:
    """Definition of one controlled local-training experiment."""

    experiment_id: str
    num_examples: int
    batch_size: int
    filename: str


EXPERIMENT_SPECS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec("E1", 10, 16, "experiment_10_batch16.json"),
    ExperimentSpec("E2", 10, 32, "experiment_10_batch32.json"),
    ExperimentSpec("E3", 50, 16, "experiment_50_batch16.json"),
    ExperimentSpec("E4", 50, 32, "experiment_50_batch32.json"),
    ExperimentSpec("E5", 200, 16, "experiment_200_batch16.json"),
    ExperimentSpec("E6", 200, 32, "experiment_200_batch32.json"),
)


def compute_batch_sizes(num_examples: int, batch_size: int) -> list[int]:
    """Return exact batch sizes processed when incomplete batches are kept."""
    if num_examples <= 0:
        raise ValueError("num_examples must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    full_batches, remainder = divmod(num_examples, batch_size)
    sizes = [batch_size] * full_batches
    if remainder:
        sizes.append(remainder)
    return sizes


def stratified_subset_indices(
    labels: np.ndarray,
    num_examples: int,
    seed: int = LOCAL_SEED,
) -> np.ndarray:
    """Select a reproducible stratified subset of indices without replacement.

    Guarantees:
    - exact requested ``num_examples`` (raises ``ValueError`` if impossible);
    - both classes (0 and 1) represented when both exist in ``labels`` and
      ``num_examples >= 2``;
    - no oversampling, duplication, or synthetic records.
    """
    y = np.asarray(labels, dtype=np.int64)
    if y.ndim != 1:
        raise ValueError("labels must be 1-dimensional")
    total = int(y.shape[0])
    if num_examples <= 0 or num_examples > total:
        raise ValueError(
            f"Cannot select {num_examples} examples from {total} available training rows"
        )
    idx0 = np.flatnonzero(y == 0)
    idx1 = np.flatnonzero(y == 1)
    if idx0.size + idx1.size != total:
        raise ValueError("labels must contain only 0 and 1")

    if idx0.size == 0 or idx1.size == 0:
        if num_examples > total:
            raise ValueError("Not enough rows for requested subset")
        rng = np.random.default_rng(seed)
        chosen = np.sort(rng.choice(total, size=num_examples, replace=False))
        return chosen

    if num_examples < 2:
        raise ValueError("Cannot include both classes when num_examples < 2")

    prop1 = idx1.size / total
    n1 = int(round(num_examples * prop1))
    # Ensure both classes are included where dataset permits.
    n1 = max(1, min(num_examples - 1, n1))
    n1 = min(n1, int(idx1.size))
    n0 = num_examples - n1
    if n0 > int(idx0.size):
        raise ValueError(
            f"Cannot construct exact stratified subset of {num_examples}: "
            f"available safe={idx0.size}, scam={idx1.size}"
        )

    rng = np.random.default_rng(seed)
    chosen0 = rng.choice(idx0, size=n0, replace=False)
    chosen1 = rng.choice(idx1, size=n1, replace=False)
    return np.sort(np.concatenate([chosen0, chosen1]))


def weighted_binary_crossentropy_float64(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_weights: dict[int, float] = ORIGINAL_CLASS_WEIGHTS,
) -> float:
    """Compute exact class-weighted binary cross-entropy in float64."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    weights = np.where(yt >= 0.5, float(class_weights[1]), float(class_weights[0]))
    losses = -(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp))
    return float(np.mean(weights * losses))


def unweighted_binary_crossentropy_float64(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Compute exact unweighted binary cross-entropy in float64."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    losses = -(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp))
    return float(np.mean(losses))


def compute_weight_movement(
    initial_kernel: np.ndarray,
    initial_bias: float,
    final_kernel: np.ndarray,
    final_bias: float,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute float64 kernel and bias movement statistics."""
    k0 = np.asarray(initial_kernel, dtype=np.float64).reshape(-1)
    k1 = np.asarray(final_kernel, dtype=np.float64).reshape(-1)
    if k0.shape != (FEATURE_DIM,) or k1.shape != (FEATURE_DIM,):
        raise ValueError(f"kernel arrays must have shape ({FEATURE_DIM},)")
    b0 = float(np.float64(initial_bias))
    b1 = float(np.float64(final_bias))

    delta_k = k1 - k0
    kernel_movement = {
        "l2_norm": float(np.linalg.norm(delta_k)),
        "max_abs_change": float(np.max(np.abs(delta_k))),
        "final_min": float(np.min(k1)),
        "final_max": float(np.max(k1)),
        "final_max_abs": float(np.max(np.abs(k1))),
        "initial_min": float(np.min(k0)),
        "initial_max": float(np.max(k0)),
        "exceeds_abs_100": bool(np.max(np.abs(k1)) > ABS_THRESHOLD_CHECK),
    }
    bias_movement = {
        "initial_bias": b0,
        "final_bias": b1,
        "abs_change": float(abs(b1 - b0)),
        "signed_change": float(b1 - b0),
        "exceeds_abs_100": bool(abs(b1) > ABS_THRESHOLD_CHECK),
    }
    return kernel_movement, bias_movement


def _build_sgd_model_from_bundle(
    bundle: dict[str, Any],
    *,
    learning_rate: float = LOCAL_LEARNING_RATE,
):
    """Instantiate a fresh model with exact Round 0 weights and SGD optimizer."""
    import tensorflow as tf  # type: ignore

    model = load_bundle_into_model(bundle)
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=float(learning_rate)),
        loss="binary_crossentropy",
    )
    assert_model_architecture(model)
    return model


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _run_single_experiment(
    spec: ExperimentSpec,
    *,
    bundle: dict[str, Any],
    initial_kernel: np.ndarray,
    initial_bias: float,
    X_subset: np.ndarray,
    y_subset: np.ndarray,
    seed: int,
    class_weights: dict[int, float],
    learning_rate: float,
    epochs: int,
) -> dict[str, Any]:
    """Run one independent local-training experiment starting from Round 0 weights."""
    import tensorflow as tf  # type: ignore

    if X_subset.shape[0] != spec.num_examples or y_subset.shape[0] != spec.num_examples:
        raise ValueError(
            f"{spec.experiment_id}: expected {spec.num_examples} rows, "
            f"got X={X_subset.shape[0]}, y={y_subset.shape[0]}"
        )

    set_global_seed(seed)
    model = _build_sgd_model_from_bundle(bundle, learning_rate=learning_rate)

    # Confirm exact Round 0 starting weights before training.
    loaded_k, loaded_b = model.get_weights()
    loaded_k_flat = np.asarray(loaded_k, dtype=np.float32).reshape(-1)
    loaded_b_val = float(np.asarray(loaded_b, dtype=np.float32).reshape(-1)[0])
    start_k_diff = float(
        np.max(np.abs(loaded_k_flat.astype(np.float64) - initial_kernel.astype(np.float64)))
    )
    start_b_diff = float(abs(np.float64(loaded_b_val) - np.float64(initial_bias)))
    if start_k_diff != 0.0 or start_b_diff != 0.0:
        raise TrainingError(
            f"{spec.experiment_id}: initial weights do not exactly match Round 0 bundle "
            f"(kernel_diff={start_k_diff}, bias_diff={start_b_diff})"
        )

    # Initial predictions and exact weighted/unweighted BCE before training.
    init_probs = np.asarray(
        model.predict(X_subset, batch_size=max(spec.batch_size, spec.num_examples), verbose=0),
        dtype=np.float64,
    ).reshape(-1)
    initial_loss = weighted_binary_crossentropy_float64(y_subset, init_probs, class_weights)
    initial_unweighted_loss = unweighted_binary_crossentropy_float64(y_subset, init_probs)

    expected_batch_sizes = compute_batch_sizes(spec.num_examples, spec.batch_size)
    batches_seen = 0

    class _BatchCounter(tf.keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            nonlocal batches_seen
            batches_seen += 1

    history = model.fit(
        X_subset,
        y_subset,
        epochs=epochs,
        batch_size=spec.batch_size,
        class_weight=class_weights,
        shuffle=True,
        verbose=0,
        callbacks=[_BatchCounter()],
    )
    epochs_completed = len(history.history.get("loss", []))
    fit_epoch_weighted_loss = float(history.history["loss"][-1])
    if epochs_completed != epochs:
        raise TrainingError(
            f"{spec.experiment_id}: expected {epochs} epoch(s), completed {epochs_completed}"
        )
    if batches_seen != len(expected_batch_sizes) * epochs:
        raise TrainingError(
            f"{spec.experiment_id}: expected {len(expected_batch_sizes) * epochs} batches, "
            f"saw {batches_seen}"
        )

    # Final predictions and exact weighted/unweighted BCE after 1 epoch.
    final_probs = np.asarray(
        model.predict(X_subset, batch_size=max(spec.batch_size, spec.num_examples), verbose=0),
        dtype=np.float64,
    ).reshape(-1)
    final_loss = weighted_binary_crossentropy_float64(y_subset, final_probs, class_weights)
    final_unweighted_loss = unweighted_binary_crossentropy_float64(y_subset, final_probs)

    final_k, final_b = model.get_weights()
    final_k_flat = np.asarray(final_k, dtype=np.float32).reshape(-1)
    final_b_val = float(np.asarray(final_b, dtype=np.float32).reshape(-1)[0])
    if not (np.all(np.isfinite(final_k_flat)) and math.isfinite(final_b_val)):
        raise TrainingError(f"{spec.experiment_id}: produced non-finite weights")

    kernel_movement, bias_movement = compute_weight_movement(
        initial_kernel, initial_bias, final_k_flat, final_b_val
    )

    safe_count = int(np.sum(y_subset == 0))
    scam_count = int(np.sum(y_subset == 1))

    return {
        "experiment_id": spec.experiment_id,
        "output_file": spec.filename,
        "training_config": {
            "starting_model": "Round 0 model_bundle.json",
            "starting_bundle_round": int(bundle["metadata"]["round"]),
            "optimizer": LOCAL_OPTIMIZER,
            "learning_rate": float(learning_rate),
            "epochs": int(epochs),
            "batch_size": int(spec.batch_size),
            "expected_batch_sizes": expected_batch_sizes,
            "batches_completed": int(batches_seen),
            "drop_remainder": False,
            "loss": "binary_crossentropy",
            "class_weights": {"0": float(class_weights[0]), "1": float(class_weights[1])},
            "feature_spec_version": FEATURE_SPEC_VERSION,
            "feature_dim": FEATURE_DIM,
            "weight_dtype": WEIGHT_DTYPE,
            "parameter_count": EXPECTED_PARAMETER_COUNT,
            "shuffle": True,
        },
        "random_seed": int(seed),
        "dataset": {
            "split": "train",
            "num_examples": int(X_subset.shape[0]),
            "safe_count": safe_count,
            "scam_count": scam_count,
            "scam_rate": round(scam_count / X_subset.shape[0], 6),
        },
        "initial_weight_verification": {
            "matches_round0_exact": True,
            "max_abs_kernel_diff_from_round0": start_k_diff,
            "abs_bias_diff_from_round0": start_b_diff,
        },
        "metrics": {
            "initial_loss": initial_loss,
            "final_loss": final_loss,
            "loss_change": float(final_loss - initial_loss),
            "loss_type": "class_weighted_binary_crossentropy_float64",
            "initial_unweighted_loss": initial_unweighted_loss,
            "final_unweighted_loss": final_unweighted_loss,
            "fit_epoch_weighted_loss": fit_epoch_weighted_loss,
            "epochs_completed": int(epochs_completed),
            "actual_examples_processed": int(X_subset.shape[0] * epochs_completed),
        },
        "kernel_movement": kernel_movement,
        "bias_movement": bias_movement,
        "final_kernel_range": {
            "min": kernel_movement["final_min"],
            "max": kernel_movement["final_max"],
            "max_abs": kernel_movement["final_max_abs"],
            "exceeds_abs_100": kernel_movement["exceeds_abs_100"],
        },
        "num_examples": int(X_subset.shape[0]),
    }


def render_experiments_markdown(summary: dict[str, Any]) -> str:
    """Render human-readable Markdown report from experiment summary."""
    lines = [
        "# Hoaxprotekt Phase 3B — Local Training Experiments Report",
        "",
        "- **Starting model:** Round 0 trained bundle (`artifacts/phase2/model_bundle.json`)",
        f"- **Round 0 SHA-256 (before):** `{summary['round0_integrity']['sha256_before']}`",
        f"- **Round 0 SHA-256 (after):** `{summary['round0_integrity']['sha256_after']}`",
        f"- **Integrity unchanged:** `{summary['round0_integrity']['unchanged']}`",
        f"- **Optimizer / LR / Epochs:** `{LOCAL_OPTIMIZER}` / `{LOCAL_LEARNING_RATE}` / `{LOCAL_EPOCHS}`",
        f"- **Original class weights:** label `0` = `{ORIGINAL_CLASS_WEIGHTS[0]}`, label `1` = `{ORIGINAL_CLASS_WEIGHTS[1]}`",
        f"- **Feature spec:** `{FEATURE_SPEC_VERSION}` ({FEATURE_DIM} dims, `{WEIGHT_DTYPE}`)",
        f"- **Random seed:** `{summary['random_seed']}`",
        "- **Sampling split:** approved `train.csv` only (no validation or test rows used)",
        "- **Loss definition:** class-weighted binary cross-entropy (float64) evaluated on the full subset before and after 1 epoch",
        "",
        "## Experiment Results",
        "",
        "| ID | Examples | Safe / Scam | Batch Size | Batches | Init Loss | Final Loss | Kernel L2 | Max |Δk| | Init Bias | Final Bias | |Δb| | Kernel Min | Kernel Max | > ±100? |",
        "| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for exp in summary["experiments"]:
        ds = exp["dataset"]
        m = exp["metrics"]
        km = exp["kernel_movement"]
        bm = exp["bias_movement"]
        exceeds = km["exceeds_abs_100"] or bm["exceeds_abs_100"]
        lines.append(
            f"| {exp['experiment_id']} | {exp['num_examples']} | "
            f"{ds['safe_count']} / {ds['scam_count']} | {exp['training_config']['batch_size']} | "
            f"{exp['training_config']['expected_batch_sizes']} | "
            f"{m['initial_loss']:.6f} | {m['final_loss']:.6f} | "
            f"{km['l2_norm']:.6f} | {km['max_abs_change']:.6f} | "
            f"{bm['initial_bias']:.6f} | {bm['final_bias']:.6f} | {bm['abs_change']:.6f} | "
            f"{km['final_min']:.6f} | {km['final_max']:.6f} | {exceeds} |"
        )

    agg = summary["aggregates"]
    lines.extend(
        [
            "",
            "## Aggregate Observations",
            "",
            f"- **Max observed kernel L2 movement:** `{agg['max_kernel_l2_norm']:.6f}` ({agg['max_kernel_l2_experiment']})",
            f"- **Max observed |Δkernel|:** `{agg['max_abs_kernel_change']:.6f}` ({agg['max_abs_kernel_change_experiment']})",
            f"- **Max observed |Δbias|:** `{agg['max_abs_bias_change']:.6f}` ({agg['max_abs_bias_change_experiment']})",
            f"- **Max resulting |weight| (kernel & bias):** `{agg['max_resulting_abs_weight']:.6f}` ({agg['max_resulting_abs_weight_experiment']})",
            f"- **Any value exceeding ±100:** `{agg['any_value_exceeds_abs_100']}`",
            "",
            "## Batch Size 16 vs 32 Comparison",
            "",
            "| Size | Batch 16 Kernel L2 | Batch 32 Kernel L2 | Batch 16 |Δb| | Batch 32 |Δb| | Batch 16 Final Loss | Batch 32 Final Loss |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary["batch_size_comparisons"]:
        lines.append(
            f"| {row['num_examples']} | {row['batch16_kernel_l2']:.6f} | "
            f"{row['batch32_kernel_l2']:.6f} | {row['batch16_abs_bias_change']:.6f} | "
            f"{row['batch32_abs_bias_change']:.6f} | {row['batch16_final_loss']:.6f} | "
            f"{row['batch32_final_loss']:.6f} |"
        )

    lines.extend(
        [
            "",
            "## Notes & Limitations",
            "",
            "- Experiments reuse the exact full-precision original Round 0 class weights from `artifacts/phase2/training_report.json` (`0.5295873689797002`, `8.949551569506726`).",
            "- Same stratified subset is used for batch size 16 and 32 at each dataset size (10, 50, 200).",
            "- Every experiment initializes independently from the exact unmodified Round 0 bundle.",
            "- No validation or test examples are used.",
            "- No raw message text or personal data is stored in any experiment output.",
            "- Incomplete final batches are kept (`drop_remainder=False`).",
            "- No backend weight-movement limit recommendation is made in this report.",
            "",
        ]
    )
    return "\n".join(lines)


def run_local_training_experiments(
    *,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    bundle_path: str | Path = ROUND0_BUNDLE_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    approval_path: str | Path = DEFAULT_APPROVAL_PATH,
    seed: int = LOCAL_SEED,
    expected_bundle_sha256: str | None = EXPECTED_ROUND0_BUNDLE_SHA256,
    specs: Sequence[ExperimentSpec] = EXPERIMENT_SPECS,
    class_weights: dict[int, float] = ORIGINAL_CLASS_WEIGHTS,
    learning_rate: float = LOCAL_LEARNING_RATE,
    epochs: int = LOCAL_EPOCHS,
) -> dict[str, Any]:
    """Execute all controlled local-training experiments and save artifacts."""
    ds_dir = Path(dataset_dir)
    b_path = Path(bundle_path)
    out_dir = Path(output_dir)

    # 1. Verify approval gate and dataset integrity.
    require_dataset_approval(ds_dir, approval_path)
    verify_processed_dataset(ds_dir)
    if not tensorflow_available():
        raise TrainingError("TensorFlow is required to run local training experiments")

    # 2. Verify and load original Round 0 bundle before any experiment.
    sha_before = sha256_file(b_path)
    if expected_bundle_sha256 is not None and sha_before.lower() != expected_bundle_sha256.lower():
        raise TrainingError(
            f"Round 0 bundle SHA-256 mismatch: expected {expected_bundle_sha256}, got {sha_before}"
        )
    bundle = validate_bundle(load_bundle(b_path))
    initial_kernel = np.asarray(bundle["weights"]["kernel"], dtype=np.float32).reshape(-1).copy()
    initial_bias = float(np.float32(bundle["weights"]["bias"]))

    # 3. Load approved TRAIN split only (never val or test).
    train_frame = read_processed_csv(ds_dir / "train.csv")
    if not (train_frame["split"].astype(str) == "train").all():
        raise TrainingError("train.csv contains rows not belonging to the 'train' split")
    all_labels = train_frame["label"].astype(str).astype(np.int64).to_numpy()
    all_messages = train_frame["message"].tolist()

    # 4. Build one shared reproducible stratified subset per requested size.
    unique_sizes = sorted({spec.num_examples for spec in specs})
    subsets: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    subset_indices_map: dict[int, np.ndarray] = {}
    for size in unique_sizes:
        # Shared subset per size ensures batch-size 16 and 32 use identical rows.
        idx = stratified_subset_indices(all_labels, size, seed=seed)
        subset_indices_map[size] = idx
        sub_messages = [all_messages[int(i)] for i in idx]
        X_sub = extract_feature_matrix(sub_messages)
        y_sub = all_labels[idx].copy()
        if X_sub.dtype != np.float32 or X_sub.shape != (size, FEATURE_DIM):
            raise TrainingError(f"Unexpected subset feature matrix shape for size {size}: {X_sub.shape}")
        subsets[size] = (X_sub, y_sub)

    # Confirm reference probability evaluation works on Round 0 bundle.
    _ = predict_probability_matrix(subsets[unique_sizes[0]][0], bundle)

    # 5. Execute each experiment independently from Round 0 weights.
    results: list[dict[str, Any]] = []
    for spec in specs:
        X_sub, y_sub = subsets[spec.num_examples]
        res = _run_single_experiment(
            spec,
            bundle=bundle,
            initial_kernel=initial_kernel,
            initial_bias=initial_bias,
            X_subset=X_sub,
            y_subset=y_sub,
            seed=seed,
            class_weights=class_weights,
            learning_rate=learning_rate,
            epochs=epochs,
        )
        results.append(res)

    # 6. Verify Round 0 bundle SHA-256 unchanged after all experiments.
    sha_after = sha256_file(b_path)
    if sha_after != sha_before:
        raise TrainingError(
            f"Round 0 bundle changed during experiments: before={sha_before}, after={sha_after}"
        )

    # 7. Compute aggregate summary and batch-size comparisons.
    max_l2_exp = max(results, key=lambda r: r["kernel_movement"]["l2_norm"])
    max_dk_exp = max(results, key=lambda r: r["kernel_movement"]["max_abs_change"])
    max_db_exp = max(results, key=lambda r: r["bias_movement"]["abs_change"])
    max_abs_exp = max(
        results,
        key=lambda r: max(
            r["kernel_movement"]["final_max_abs"], abs(r["bias_movement"]["final_bias"])
        ),
    )
    max_abs_val = max(
        max_abs_exp["kernel_movement"]["final_max_abs"],
        abs(max_abs_exp["bias_movement"]["final_bias"]),
    )

    by_size_batch = {
        (r["num_examples"], r["training_config"]["batch_size"]): r for r in results
    }
    comparisons: list[dict[str, Any]] = []
    for size in unique_sizes:
        r16 = by_size_batch.get((size, 16))
        r32 = by_size_batch.get((size, 32))
        if r16 is not None and r32 is not None:
            comparisons.append(
                {
                    "num_examples": size,
                    "batch16_id": r16["experiment_id"],
                    "batch32_id": r32["experiment_id"],
                    "batch16_kernel_l2": r16["kernel_movement"]["l2_norm"],
                    "batch32_kernel_l2": r32["kernel_movement"]["l2_norm"],
                    "batch16_max_abs_kernel_change": r16["kernel_movement"]["max_abs_change"],
                    "batch32_max_abs_kernel_change": r32["kernel_movement"]["max_abs_change"],
                    "batch16_abs_bias_change": r16["bias_movement"]["abs_change"],
                    "batch32_abs_bias_change": r32["bias_movement"]["abs_change"],
                    "batch16_final_loss": r16["metrics"]["final_loss"],
                    "batch32_final_loss": r32["metrics"]["final_loss"],
                }
            )

    summary: dict[str, Any] = {
        "schema": "hoaxprotekt.phase3b-local-experiments-v1",
        "random_seed": int(seed),
        "dataset_dir": str(ds_dir),
        "dataset_split_used": "train",
        "bundle_path": str(b_path),
        "round0_integrity": {
            "expected_sha256": expected_bundle_sha256,
            "sha256_before": sha_before,
            "sha256_after": sha_after,
            "unchanged": True,
            "initial_bias": float(initial_bias),
            "initial_kernel_min": float(np.min(initial_kernel.astype(np.float64))),
            "initial_kernel_max": float(np.max(initial_kernel.astype(np.float64))),
            "all_experiments_matched_round0_start": all(
                r["initial_weight_verification"]["matches_round0_exact"] for r in results
            ),
        },
        "class_weights_used": {"0": float(class_weights[0]), "1": float(class_weights[1])},
        "experiments": results,
        "batch_size_comparisons": comparisons,
        "aggregates": {
            "max_kernel_l2_norm": max_l2_exp["kernel_movement"]["l2_norm"],
            "max_kernel_l2_experiment": max_l2_exp["experiment_id"],
            "max_abs_kernel_change": max_dk_exp["kernel_movement"]["max_abs_change"],
            "max_abs_kernel_change_experiment": max_dk_exp["experiment_id"],
            "max_abs_bias_change": max_db_exp["bias_movement"]["abs_change"],
            "max_abs_bias_change_experiment": max_db_exp["experiment_id"],
            "max_resulting_abs_weight": float(max_abs_val),
            "max_resulting_abs_weight_experiment": max_abs_exp["experiment_id"],
            "any_value_exceeds_abs_100": bool(max_abs_val > ABS_THRESHOLD_CHECK),
        },
    }

    # 8. Write all experiment JSONs, summary JSON, and Markdown report.
    out_dir.mkdir(parents=True, exist_ok=True)
    for res in results:
        _write_json(out_dir / res["output_file"], res)
    _write_json(out_dir / "summary.json", summary)
    (out_dir / "report.md").write_text(
        render_experiments_markdown(summary), encoding="utf-8", newline="\n"
    )
    return summary
