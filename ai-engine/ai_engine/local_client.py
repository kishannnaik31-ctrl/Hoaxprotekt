"""Local federated client training and update generation for Hoaxprotekt.

This module reuses the established feature extractor, Round 0 bundle loader,
model factory, and Phase 3B SGD configuration. It does not perform network I/O.
Generated payloads and audit reports are written locally only.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .approval import require_dataset_approval, sha256_file
from .bundle import load_bundle, validate_bundle
from .datasets import read_processed_csv, verify_processed_dataset
from .features import FEATURE_DIM, FEATURE_SPEC_VERSION, extract_feature_matrix
from .local_experiments import (
    DEFAULT_APPROVAL_PATH,
    DEFAULT_DATASET_DIR,
    LOCAL_EPOCHS,
    LOCAL_LEARNING_RATE,
    LOCAL_SEED,
    ORIGINAL_CLASS_WEIGHTS,
    _build_sgd_model_from_bundle,
    compute_batch_sizes,
    stratified_subset_indices,
    weighted_binary_crossentropy_float64,
)
from .model import assert_model_architecture, set_global_seed
from .update_validation import MAX_UPDATE_EXAMPLES, validate_client_id, validate_update_payload

ROUND0_SHA256 = "77515a3b75d59ba80d96d12e4df3cf21157581702f4ed13b9e514cd8805c9c8e"
DEFAULT_BATCH_SIZE = 16
DEFAULT_MIN_CLIENT_EXAMPLES = 50  # Confirmed minimum examples per client update.
DEFAULT_MAX_CLIENT_EXAMPLES = MAX_UPDATE_EXAMPLES  # Confirmed backend maximum of 1,000 examples.
DEFAULT_OUTPUT_DIR = Path("artifacts/federated_client_updates")


class LocalClientTrainingError(RuntimeError):
    """Raised when client data or local training cannot safely produce an update."""


@dataclass(frozen=True)
class ClientDataset:
    client_id: str
    messages: tuple[str, ...]
    labels: np.ndarray
    provenance: str

    @property
    def num_examples(self) -> int:
        return int(self.labels.shape[0])


def _validate_labels(values: Sequence[Any], *, context: str) -> np.ndarray:
    labels: list[int] = []
    for index, value in enumerate(values):
        text = str(value).strip()
        if text not in {"0", "1"}:
            raise LocalClientTrainingError(
                f"{context}: label at row {index + 1} must be 0 or 1."
            )
        labels.append(int(text))
    result = np.asarray(labels, dtype=np.int64)
    if result.ndim != 1 or result.size == 0:
        raise LocalClientTrainingError(f"{context}: dataset must contain at least one labelled row.")
    return result


def _build_client_dataset(
    client_id: str,
    messages: Sequence[Any],
    labels: Sequence[Any],
    *,
    provenance: str,
    min_examples: int,
) -> ClientDataset:
    normalized_id = validate_client_id(client_id)
    if min_examples < 1:
        raise LocalClientTrainingError("min_examples must be at least 1.")
    if len(messages) != len(labels):
        raise LocalClientTrainingError(f"{normalized_id}: message and label counts do not match.")
    clean_messages: list[str] = []
    for index, message in enumerate(messages):
        if not isinstance(message, str) or not message.strip():
            raise LocalClientTrainingError(
                f"{normalized_id}: message at row {index + 1} must be a non-empty string."
            )
        clean_messages.append(message)
    y = _validate_labels(labels, context=normalized_id)
    if len(clean_messages) < min_examples:
        raise LocalClientTrainingError(
            f"{normalized_id}: {len(clean_messages)} labelled examples; at least {min_examples} required."
        )
    return ClientDataset(
        client_id=normalized_id,
        messages=tuple(clean_messages),
        labels=y,
        provenance=provenance,
    )


def load_client_csv(
    client_id: str,
    csv_path: str | Path,
    *,
    min_examples: int = DEFAULT_MIN_CLIENT_EXAMPLES,
) -> ClientDataset:
    """Load one independent client CSV containing at least message,label columns.

    Optional canonical columns (record_id, category, source, split) are accepted.
    If a split column exists, every row must be marked 'train'. Raw content is
    used only in memory for local feature extraction and is never written to
    update or report files.
    """
    path = Path(csv_path)
    if not path.is_file():
        raise LocalClientTrainingError(f"Client CSV not found: {path}")
    try:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except Exception as exc:
        raise LocalClientTrainingError(f"Could not read client CSV {path.name}: {exc}") from exc
    required = {"message", "label"}
    missing = required - set(frame.columns)
    if missing:
        raise LocalClientTrainingError(
            f"{path.name}: missing required column(s): {', '.join(sorted(missing))}."
        )
    if "split" in frame.columns and not (frame["split"].astype(str) == "train").all():
        raise LocalClientTrainingError(f"{path.name}: client CSV may contain training rows only.")
    return _build_client_dataset(
        client_id,
        frame["message"].tolist(),
        frame["label"].tolist(),
        provenance="independent_client_csv",
        min_examples=min_examples,
    )


def partition_approved_training_data(
    *,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    approval_path: str | Path = DEFAULT_APPROVAL_PATH,
    client_ids: Sequence[str] = ("client-1", "client-2", "client-3"),
    seed: int = LOCAL_SEED,
    min_examples: int = DEFAULT_MIN_CLIENT_EXAMPLES,
) -> list[ClientDataset]:
    """Partition the approved train split into non-overlapping simulated clients.

    Every source row is assigned exactly once. Labels are stratified across the
    clients where the source class counts permit it. No validation/test rows are
    loaded or used.
    """
    ids = [validate_client_id(value) for value in client_ids]
    if len(ids) != 3 or len(set(ids)) != 3:
        raise LocalClientTrainingError("Simulation requires exactly three distinct client IDs.")

    directory = Path(dataset_dir)
    require_dataset_approval(directory, Path(approval_path))
    verify_processed_dataset(directory)
    train_path = directory / "train.csv"
    if not train_path.is_file():
        raise LocalClientTrainingError("Approved dataset is missing train.csv.")
    frame = read_processed_csv(train_path)
    if not {"message", "label", "split"}.issubset(frame.columns):
        raise LocalClientTrainingError("Approved train.csv is missing message, label or split columns.")
    if not (frame["split"].astype(str) == "train").all():
        raise LocalClientTrainingError("train.csv contains rows outside the train split.")

    messages = frame["message"].tolist()
    labels = _validate_labels(frame["label"].tolist(), context="approved train.csv")
    rng = np.random.default_rng(seed)
    client_indices: list[list[int]] = [[] for _ in ids]
    for class_label in (0, 1):
        class_indices = np.flatnonzero(labels == class_label).copy()
        rng.shuffle(class_indices)
        for client_index, chunk in enumerate(np.array_split(class_indices, len(ids))):
            client_indices[client_index].extend(int(index) for index in chunk)

    results: list[ClientDataset] = []
    all_assigned: list[int] = []
    for client_index, client_id in enumerate(ids):
        indices = np.asarray(client_indices[client_index], dtype=np.int64)
        rng.shuffle(indices)
        all_assigned.extend(indices.tolist())
        dataset = _build_client_dataset(
            client_id,
            [messages[index] for index in indices],
            labels[indices].tolist(),
            provenance="approved_train_split_partition",
            min_examples=min_examples,
        )
        results.append(dataset)

    if len(all_assigned) != len(messages) or len(set(all_assigned)) != len(messages):
        raise LocalClientTrainingError("Simulated client partition did not assign each training row exactly once.")
    return results


def _validate_example_limits(min_examples: int, max_examples: int) -> tuple[int, int]:
    """Enforce the backend-confirmed bounds 50 <= min_examples <= max_examples <= 1000."""
    if isinstance(min_examples, bool) or not isinstance(min_examples, int):
        raise LocalClientTrainingError("min_examples must be an integer.")
    if isinstance(max_examples, bool) or not isinstance(max_examples, int):
        raise LocalClientTrainingError("max_examples must be an integer.")
    if min_examples < DEFAULT_MIN_CLIENT_EXAMPLES or min_examples > DEFAULT_MAX_CLIENT_EXAMPLES:
        raise LocalClientTrainingError(
            f"min_examples must be between {DEFAULT_MIN_CLIENT_EXAMPLES} and "
            f"{DEFAULT_MAX_CLIENT_EXAMPLES}; got {min_examples}."
        )
    if max_examples < DEFAULT_MIN_CLIENT_EXAMPLES or max_examples > DEFAULT_MAX_CLIENT_EXAMPLES:
        raise LocalClientTrainingError(
            f"max_examples must be between {DEFAULT_MIN_CLIENT_EXAMPLES} and "
            f"{DEFAULT_MAX_CLIENT_EXAMPLES}; got {max_examples}."
        )
    if min_examples > max_examples:
        raise LocalClientTrainingError(
            f"min_examples ({min_examples}) cannot exceed max_examples ({max_examples})."
        )
    return min_examples, max_examples


def select_stratified_client_subset(
    dataset: ClientDataset,
    *,
    max_examples: int = DEFAULT_MAX_CLIENT_EXAMPLES,
    seed: int = LOCAL_SEED,
) -> ClientDataset:
    """Return a deterministic stratified subset of at most ``max_examples`` rows."""
    if isinstance(max_examples, bool) or not isinstance(max_examples, int) or max_examples < 1:
        raise LocalClientTrainingError("max_examples must be a positive integer.")
    if dataset.num_examples <= max_examples:
        return dataset
    indices = stratified_subset_indices(dataset.labels, max_examples, seed=seed)
    return ClientDataset(
        client_id=dataset.client_id,
        messages=tuple(dataset.messages[int(index)] for index in indices),
        labels=dataset.labels[indices].copy(),
        provenance=dataset.provenance,
    )


def _load_verified_round0(bundle_path: str | Path, expected_sha256: str | None) -> tuple[dict[str, Any], str]:
    path = Path(bundle_path)
    if not path.is_file():
        raise LocalClientTrainingError(f"Round 0 bundle not found: {path}")
    actual_sha = sha256_file(path)
    required_sha = expected_sha256 or ROUND0_SHA256
    if actual_sha.lower() != required_sha.lower():
        raise LocalClientTrainingError(
            f"Round 0 SHA-256 mismatch: expected {required_sha}, got {actual_sha}."
        )
    bundle = validate_bundle(load_bundle(path))
    if int(bundle["metadata"]["round"]) != 0:
        raise LocalClientTrainingError("The starting bundle must be Round 0.")
    if bundle["feature_spec_version"] != FEATURE_SPEC_VERSION or bundle["feature_dim"] != FEATURE_DIM:
        raise LocalClientTrainingError("Round 0 bundle feature contract does not match this client.")
    return bundle, actual_sha


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def generate_client_update(
    dataset: ClientDataset,
    *,
    bundle_path: str | Path = Path("artifacts/phase2/model_bundle.json"),
    model_id: str,
    target_round: int,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    seed: int = LOCAL_SEED,
    min_examples: int = DEFAULT_MIN_CLIENT_EXAMPLES,
    max_examples: int = DEFAULT_MAX_CLIENT_EXAMPLES,
    expected_round0_sha256: str | None = ROUND0_SHA256,
    class_weights: Mapping[int, float] = ORIGINAL_CLASS_WEIGHTS,
) -> dict[str, Any]:
    """Train one client locally and write its seven-field backend update.

    Training starts from Round 0 on every invocation. It enforces
    ``50 <= actual_num_examples <= max_examples <= 1000``, performs one epoch of
    SGD at 0.01 with batch size 16 by default, and uses the original Round 0
    class weights. This function performs no network requests.
    """
    min_limit, max_limit = _validate_example_limits(min_examples, max_examples)
    if batch_size != DEFAULT_BATCH_SIZE:
        raise LocalClientTrainingError(
            f"The controlled client-training contract requires batch_size={DEFAULT_BATCH_SIZE}."
        )
    if isinstance(target_round, bool) or not isinstance(target_round, int) or target_round < 0:
        raise LocalClientTrainingError("target_round must be the non-negative round value specified by the backend contract.")
    if not isinstance(model_id, str) or not model_id.strip():
        raise LocalClientTrainingError("model_id must be supplied by the backend integration contract.")
    if dataset.num_examples < min_limit:
        raise LocalClientTrainingError(
            f"{dataset.client_id}: {dataset.num_examples} examples; at least {min_limit} required."
        )
    weights = {0: float(class_weights[0]), 1: float(class_weights[1])}
    if any(not math.isfinite(value) or value <= 0 for value in weights.values()):
        raise LocalClientTrainingError("Both class weights must be finite positive numbers.")

    original_num_examples = dataset.num_examples
    original_safe_count = int(np.sum(dataset.labels == 0))
    original_scam_count = int(np.sum(dataset.labels == 1))
    training_dataset = select_stratified_client_subset(
        dataset,
        max_examples=max_limit,
        seed=seed,
    )
    actual_num_examples = training_dataset.num_examples
    if (
        actual_num_examples < min_limit
        or actual_num_examples > max_limit
        or actual_num_examples < DEFAULT_MIN_CLIENT_EXAMPLES
        or actual_num_examples > DEFAULT_MAX_CLIENT_EXAMPLES
    ):
        raise LocalClientTrainingError(
            f"{dataset.client_id}: actual_num_examples ({actual_num_examples}) must be within "
            f"[{min_limit}, {max_limit}] and [{DEFAULT_MIN_CLIENT_EXAMPLES}, {DEFAULT_MAX_CLIENT_EXAMPLES}]."
        )
    sampling_applied = actual_num_examples < original_num_examples

    bundle, base_sha = _load_verified_round0(bundle_path, expected_round0_sha256)
    X = np.asarray(extract_feature_matrix(training_dataset.messages), dtype=np.float32)
    y = np.asarray(training_dataset.labels, dtype=np.float32)
    if X.shape != (actual_num_examples, FEATURE_DIM) or not np.all(np.isfinite(X)):
        raise LocalClientTrainingError(
            f"{training_dataset.client_id}: feature matrix must be finite with shape ({actual_num_examples}, {FEATURE_DIM})."
        )
    if y.shape != (actual_num_examples,) or not np.all(np.isin(y, (0.0, 1.0))):
        raise LocalClientTrainingError(f"{training_dataset.client_id}: labels must be a 1-D binary vector.")

    # Re-seed before building each client's independent model, matching E3 setup.
    set_global_seed(seed)
    model = _build_sgd_model_from_bundle(
        bundle,
        learning_rate=LOCAL_LEARNING_RATE,
    )
    assert_model_architecture(model)
    initial_kernel, initial_bias = model.get_weights()
    expected_kernel = np.asarray(bundle["weights"]["kernel"], dtype=np.float32).reshape(FEATURE_DIM, 1)
    expected_bias = np.asarray([bundle["weights"]["bias"]], dtype=np.float32)
    if not np.array_equal(initial_kernel, expected_kernel) or not np.array_equal(initial_bias, expected_bias):
        raise LocalClientTrainingError("Fresh client model did not initialize exactly from Round 0.")

    initial_probabilities = np.asarray(model.predict(X, batch_size=max(batch_size, len(X)), verbose=0), dtype=np.float64).reshape(-1)
    initial_loss = weighted_binary_crossentropy_float64(training_dataset.labels, initial_probabilities, dict(weights))

    expected_batches = compute_batch_sizes(len(X), batch_size)
    batches_seen = 0
    import tensorflow as tf  # lazy import; package validation remains TF-independent

    class _BatchCounter(tf.keras.callbacks.Callback):
        def on_train_batch_end(self, batch, logs=None):
            nonlocal batches_seen
            batches_seen += 1

    history = model.fit(
        X,
        y,
        epochs=LOCAL_EPOCHS,
        batch_size=batch_size,
        class_weight=dict(weights),
        shuffle=True,
        verbose=0,
        callbacks=[_BatchCounter()],
    )
    epochs_completed = len(history.history.get("loss", []))
    if epochs_completed != LOCAL_EPOCHS or batches_seen != len(expected_batches):
        raise LocalClientTrainingError(
            f"{training_dataset.client_id}: expected 1 epoch and {len(expected_batches)} batches; "
            f"observed {epochs_completed} epoch(s), {batches_seen} batch(es)."
        )

    # The baseline file is read-only in this pipeline; confirm its checksum
    # remained stable before exporting anything.
    if sha256_file(bundle_path).lower() != base_sha.lower():
        raise LocalClientTrainingError("Round 0 bundle SHA-256 changed during local training.")

    final_probabilities = np.asarray(model.predict(X, batch_size=max(batch_size, len(X)), verbose=0), dtype=np.float64).reshape(-1)
    final_loss = weighted_binary_crossentropy_float64(training_dataset.labels, final_probabilities, dict(weights))
    kernel, bias = model.get_weights()
    kernel = np.asarray(kernel, dtype=np.float32).reshape(-1)
    bias_value = float(np.asarray(bias, dtype=np.float32).reshape(-1)[0])
    if kernel.shape != (FEATURE_DIM,) or not np.all(np.isfinite(kernel)) or not math.isfinite(bias_value):
        raise LocalClientTrainingError(f"{training_dataset.client_id}: model produced invalid parameters.")

    payload = validate_update_payload({
        "format_version": 1,
        "round": int(target_round),
        "client_id": training_dataset.client_id,
        "model_id": model_id.strip(),
        "num_examples": actual_num_examples,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "weights": {"kernel": kernel.tolist(), "bias": bias_value},
    })

    safe_count = int(np.sum(training_dataset.labels == 0))
    scam_count = int(np.sum(training_dataset.labels == 1))
    client_tag = re.sub(r"[^A-Za-z0-9_.-]", "_", training_dataset.client_id)
    out = Path(output_dir)
    payload_path = out / f"{client_tag}_update.json"
    report_path = out / f"{client_tag}_report.json"
    _write_json(payload_path, payload)
    report = {
        "schema": "hoaxprotekt.local-client-training-report-v1",
        "client_id": training_dataset.client_id,
        "base_bundle_round": 0,
        "base_bundle_sha256": base_sha,
        "target_round": target_round,
        "model_id": model_id.strip(),
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "feature_dim": FEATURE_DIM,
        "optimizer": "SGD",
        "learning_rate": float(LOCAL_LEARNING_RATE),
        "epochs": int(LOCAL_EPOCHS),
        "batch_size": batch_size,
        "batch_sizes": expected_batches,
        "class_weights": {"0": weights[0], "1": weights[1]},
        "original_num_examples": original_num_examples,
        "original_safe_count": original_safe_count,
        "original_scam_count": original_scam_count,
        "num_examples": actual_num_examples,
        "actual_num_examples": actual_num_examples,
        "actual_examples_processed": actual_num_examples * LOCAL_EPOCHS,
        "sampling_applied": sampling_applied,
        "sampling_method": "stratified_subset_indices" if sampling_applied else "full_dataset",
        "sampling_seed": int(seed),
        "min_examples_limit": min_limit,
        "max_examples_limit": max_limit,
        "safe_count": safe_count,
        "scam_count": scam_count,
        "initial_weighted_loss": initial_loss,
        "final_weighted_loss": final_loss,
        "parameter_count": FEATURE_DIM + 1,
        "kernel_length": int(kernel.size),
        "bias_count": 1,
        "payload_sha256": hashlib.sha256(payload_path.read_bytes()).hexdigest(),
        "payload_file": payload_path.name,
        "provenance": training_dataset.provenance,
        "contains_raw_messages": False,
        "network_submission_performed": False,
    }
    _write_json(report_path, report)
    return {"payload": payload, "report": report, "payload_path": payload_path, "report_path": report_path}


def generate_three_simulated_client_updates(
    *,
    dataset_dir: str | Path = DEFAULT_DATASET_DIR,
    approval_path: str | Path = DEFAULT_APPROVAL_PATH,
    bundle_path: str | Path = Path("artifacts/phase2/model_bundle.json"),
    model_id: str,
    client_ids: Sequence[str] = ("client-1", "client-2", "client-3"),
    target_round: int,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = LOCAL_SEED,
    min_examples: int = DEFAULT_MIN_CLIENT_EXAMPLES,
    max_examples: int = DEFAULT_MAX_CLIENT_EXAMPLES,
    expected_round0_sha256: str | None = ROUND0_SHA256,
) -> list[dict[str, Any]]:
    """Generate three updates from a reproducible partition of approved train.csv."""
    min_limit, max_limit = _validate_example_limits(min_examples, max_examples)
    datasets = partition_approved_training_data(
        dataset_dir=dataset_dir,
        approval_path=approval_path,
        client_ids=client_ids,
        seed=seed,
        min_examples=min_limit,
    )
    results = []
    for index, client_dataset in enumerate(datasets):
        results.append(generate_client_update(
            client_dataset,
            bundle_path=bundle_path,
            model_id=model_id,
            target_round=target_round,
            output_dir=output_dir,
            seed=seed + index,
            min_examples=min_limit,
            max_examples=max_limit,
            expected_round0_sha256=expected_round0_sha256,
        ))
    return results


def generate_three_csv_client_updates(
    client_csvs: Mapping[str, str | Path],
    *,
    bundle_path: str | Path = Path("artifacts/phase2/model_bundle.json"),
    model_id: str,
    target_round: int,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = LOCAL_SEED,
    min_examples: int = DEFAULT_MIN_CLIENT_EXAMPLES,
    max_examples: int = DEFAULT_MAX_CLIENT_EXAMPLES,
    expected_round0_sha256: str | None = ROUND0_SHA256,
) -> list[dict[str, Any]]:
    """Generate updates from exactly three independent client CSV files."""
    min_limit, max_limit = _validate_example_limits(min_examples, max_examples)
    if len(client_csvs) != 3:
        raise LocalClientTrainingError("CSV mode requires exactly three client_id=path inputs.")
    datasets = [
        load_client_csv(client_id, path, min_examples=min_limit)
        for client_id, path in client_csvs.items()
    ]
    ids = [item.client_id for item in datasets]
    if len(set(ids)) != 3:
        raise LocalClientTrainingError("CSV mode requires three distinct client IDs.")
    results = []
    for index, client_dataset in enumerate(datasets):
        results.append(generate_client_update(
            client_dataset,
            bundle_path=bundle_path,
            model_id=model_id,
            target_round=target_round,
            output_dir=output_dir,
            seed=seed + index,
            min_examples=min_limit,
            max_examples=max_limit,
            expected_round0_sha256=expected_round0_sha256,
        ))
    return results


def generate_single_csv_client_update(
    *,
    client_id: str,
    csv_path: str | Path,
    bundle_path: str | Path = Path("artifacts/phase2/model_bundle.json"),
    model_id: str,
    target_round: int,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = LOCAL_SEED,
    min_examples: int = DEFAULT_MIN_CLIENT_EXAMPLES,
    max_examples: int = DEFAULT_MAX_CLIENT_EXAMPLES,
    expected_round0_sha256: str | None = ROUND0_SHA256,
) -> dict[str, Any]:
    """Generate a single local client update from one independent client CSV file."""
    min_limit, max_limit = _validate_example_limits(min_examples, max_examples)
    dataset = load_client_csv(client_id, csv_path, min_examples=min_limit)
    return generate_client_update(
        dataset,
        bundle_path=bundle_path,
        model_id=model_id,
        target_round=target_round,
        output_dir=output_dir,
        seed=seed,
        min_examples=min_limit,
        max_examples=max_limit,
        expected_round0_sha256=expected_round0_sha256,
    )
