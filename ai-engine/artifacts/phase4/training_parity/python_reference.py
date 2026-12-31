#!/usr/bin/env python3
"""Minimal self-contained Python/Keras reference for Phase 3B Experiment E3 parity.

Reproduces Experiment E3 (50 training examples, batch size 16, 1 epoch, SGD
lr=0.01, original Round 0 class weights) directly from
``training_parity_fixture.json`` without touching Round 0, datasets, or
existing training code.

Usage (from ``ai-engine/``)::

    python artifacts/phase4/training_parity/python_reference.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def build_sgd_model(
    initial_kernel: np.ndarray,
    initial_bias: float,
    *,
    feature_dim: int,
    learning_rate: float,
) -> tf.keras.Model:
    """Exact Round 0 architecture compiled with SGD for E3."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(feature_dim,), dtype="float32", name="features"),
            tf.keras.layers.Dense(1, activation="sigmoid", use_bias=True, name="logit"),
        ],
        name="hoaxprotekt_linear",
    )
    model.set_weights(
        [
            np.asarray(initial_kernel, dtype=np.float32).reshape(feature_dim, 1),
            np.asarray([initial_bias], dtype=np.float32).reshape(1),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.SGD(learning_rate=float(learning_rate)),
        loss="binary_crossentropy",
    )
    return model


def weighted_bce_float64(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    class_weights: dict[int, float],
) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    weights = np.where(yt >= 0.5, float(class_weights[1]), float(class_weights[0]))
    losses = -(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp))
    return float(np.mean(weights * losses))


def run_reference(
    fixture: dict,
    *,
    use_preordered_batches: bool = False,
) -> dict[str, float]:
    cfg = fixture["training_config"]
    seed = int(cfg["random_seed"])
    feature_dim = int(fixture["model"]["feature_dim"])
    init_k = np.asarray(fixture["model"]["initial_weights"]["kernel"], dtype=np.float32)
    init_b = float(np.float32(fixture["model"]["initial_weights"]["bias"]))

    X = np.asarray(fixture["dataset"]["features"], dtype=np.float32)
    y = np.asarray(fixture["dataset"]["labels"], dtype=np.int64)
    class_weights = {int(k): float(v) for k, v in cfg["class_weights"].items()}

    if use_preordered_batches:
        perm = list(cfg["batch_ordering"]["flat_permutation"])
        X_train = X[perm]
        y_train = y[perm]
        shuffle = False
    else:
        X_train = X
        y_train = y
        shuffle = bool(cfg["shuffle"])

    set_global_seed(seed)
    model = build_sgd_model(
        init_k,
        init_b,
        feature_dim=feature_dim,
        learning_rate=float(cfg["learning_rate"]),
    )

    init_probs = np.asarray(model.predict(X, batch_size=len(X), verbose=0), dtype=np.float64).reshape(-1)
    initial_loss = weighted_bce_float64(y, init_probs, class_weights)

    history = model.fit(
        X_train,
        y_train,
        epochs=int(cfg["epochs"]),
        batch_size=int(cfg["batch_size"]),
        class_weight=class_weights,
        shuffle=shuffle,
        verbose=0,
    )
    fit_epoch_loss = float(history.history["loss"][-1])

    final_probs = np.asarray(model.predict(X, batch_size=len(X), verbose=0), dtype=np.float64).reshape(-1)
    final_loss = weighted_bce_float64(y, final_probs, class_weights)

    final_k, final_b = model.get_weights()
    final_k_flat = np.asarray(final_k, dtype=np.float32).reshape(-1)
    final_b_val = float(np.asarray(final_b, dtype=np.float32).reshape(-1)[0])

    exp_k = np.asarray(fixture["expected"]["final_weights"]["kernel"], dtype=np.float32)
    exp_b = float(np.float32(fixture["expected"]["final_weights"]["bias"]))

    delta_k = final_k_flat.astype(np.float64) - init_k.astype(np.float64)
    return {
        "initial_weighted_loss": initial_loss,
        "final_weighted_loss": final_loss,
        "fit_epoch_weighted_loss": fit_epoch_loss,
        "final_bias": final_b_val,
        "kernel_l2_movement": float(np.linalg.norm(delta_k)),
        "max_abs_kernel_movement": float(np.max(np.abs(delta_k))),
        "abs_bias_movement": float(abs(np.float64(final_b_val) - np.float64(init_b))),
        "max_abs_kernel_diff_vs_expected": float(
            np.max(np.abs(final_k_flat.astype(np.float64) - exp_k.astype(np.float64)))
        ),
        "abs_bias_diff_vs_expected": float(abs(np.float64(final_b_val) - np.float64(exp_b))),
        "abs_initial_loss_diff_vs_expected": float(
            abs(initial_loss - float(fixture["expected"]["initial_weighted_loss"]))
        ),
        "abs_final_loss_diff_vs_expected": float(
            abs(final_loss - float(fixture["expected"]["final_weighted_loss"]))
        ),
    }


def main(argv: list[str] | None = None) -> int:
    default_fixture = Path(__file__).resolve().parent / "training_parity_fixture.json"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", default=str(default_fixture))
    args = parser.parse_args(argv)

    fixture_path = Path(args.fixture)
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    print(f"Fixture: {fixture_path}")
    print(f"Fixture SHA-256: {sha256_file(fixture_path)}")
    print(f"Initial Bundle SHA-256: {fixture['initial_bundle_sha256']}")
    print(
        f"Runtime: TensorFlow={tf.__version__}, Keras={tf.keras.__version__}, "
        f"NumPy={np.__version__}"
    )

    for label, preordered in (
        ("E3 exact (shuffle=True, seed=42)", False),
        ("E3 pre-ordered batches (shuffle=False)", True),
    ):
        res = run_reference(fixture, use_preordered_batches=preordered)
        print(f"\n[{label}]")
        for key, value in res.items():
            print(f"  {key}: {value!r}")
        assert res["max_abs_kernel_diff_vs_expected"] == 0.0
        assert res["abs_bias_diff_vs_expected"] == 0.0
        assert res["abs_initial_loss_diff_vs_expected"] == 0.0
        assert res["abs_final_loss_diff_vs_expected"] == 0.0

    print("\nPython/Keras reference reproduction PASSED (exact 0.0 diff).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
