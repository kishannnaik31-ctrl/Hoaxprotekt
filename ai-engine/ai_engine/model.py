"""TensorFlow/Keras model definition and bundle conversion (Phase 2).

The architecture is fixed by ``docs/model_spec.md`` and ``docs/weight_format.md``:

    Input("features"): float32[batch, 2048]
    Dense("logit"): units=1, activation="sigmoid", use_bias=True
    Output: float32[batch, 1] = p(scam)

Trainable parameters: kernel ``(2048, 1)`` = 2048 and bias ``(1,)`` = 1,
2,049 in total.  TensorFlow is imported lazily so the rest of the AI engine
(feature extraction, bundle validation, reference inference) works without it.
"""
from __future__ import annotations

import random
from typing import Any, Sequence

import numpy as np

from .bundle import build_bundle, validate_bundle
from .features import FEATURE_DIM

LEARNING_RATE_DEFAULT = 0.001
LEARNING_RATE_CANDIDATES = (0.01, 0.001)
BATCH_SIZE = 64
MAX_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 3
RANDOM_SEED = 42
EXPECTED_PARAMETER_COUNT = FEATURE_DIM + 1


def _import_tensorflow():
    try:
        import tensorflow as tf  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "TensorFlow is not installed. Install requirements-train.txt "
            "(tensorflow>=2.16) or run training in Google Colab."
        ) from exc
    return tf


def tensorflow_available() -> bool:
    """Return True when TensorFlow can be imported."""
    try:
        _import_tensorflow()
        return True
    except RuntimeError:
        return False


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy and TensorFlow/Keras for reproducible training."""
    tf = _import_tensorflow()
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:  # pragma: no cover - best effort on unsupported runtimes
        pass


def build_model(learning_rate: float = LEARNING_RATE_DEFAULT):
    """Build and compile the fixed logistic-regression Keras model."""
    tf = _import_tensorflow()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(FEATURE_DIM,), dtype="float32", name="features"),
            tf.keras.layers.Dense(
                1, activation="sigmoid", use_bias=True, name="logit"
            ),
        ],
        name="hoaxprotekt_linear",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(curve="ROC", name="roc_auc"),
            tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def assert_model_architecture(model: Any) -> None:
    """Verify layer names, shapes and the 2,049-parameter budget."""
    tf = _import_tensorflow()
    layers = list(model.layers)
    # Keras 3 omits the InputLayer from ``Sequential.layers`` while Keras 2
    # includes it; accept both representations but nothing else.
    input_layers = [layer for layer in layers if layer.__class__.__name__ == "InputLayer"]
    dense_layers = [layer for layer in layers if isinstance(layer, tf.keras.layers.Dense)]
    non_input_layers = [layer for layer in layers if layer.__class__.__name__ != "InputLayer"]
    if len(input_layers) > 1 or len(non_input_layers) != 1 or len(dense_layers) != 1:
        conceptual_count = len(layers) + (0 if input_layers else 1)
        raise ValueError(
            f"Expected 2 layers (features, input + logit), found {conceptual_count}"
        )
    if input_layers:
        input_layer = input_layers[0]
        if input_layer.name != "features":
            raise ValueError("First layer must be InputLayer named 'features'")
    else:
        model_inputs = list(model.inputs)
        if len(model_inputs) != 1:
            raise ValueError("Model must have exactly one input named 'features'")
        input_tensor = model_inputs[0]
        if getattr(input_tensor, "name", None) != "features":
            raise ValueError("First layer must be input named 'features'")
        input_shape = tuple(getattr(input_tensor, "shape", ()) or ())
        if len(input_shape) != 2 or input_shape[1] != FEATURE_DIM:
            raise ValueError(f"Input must have shape (None, {FEATURE_DIM})")
        if getattr(getattr(input_tensor, "dtype", None), "name", str(getattr(input_tensor, "dtype", ""))) != "float32":
            raise ValueError("Input dtype must be float32")
    dense_layer = dense_layers[0]
    if dense_layer.name != "logit":
        raise ValueError("Second layer must be Dense named 'logit'")
    if dense_layer.units != 1 or dense_layer.activation.__name__ != "sigmoid":
        raise ValueError("Dense layer must have units=1 and sigmoid activation")
    if not dense_layer.use_bias:
        raise ValueError("Dense layer must use a bias")
    if int(model.count_params()) != EXPECTED_PARAMETER_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PARAMETER_COUNT} trainable parameters, "
            f"found {int(model.count_params())}"
        )
    weights = model.get_weights()
    if len(weights) != 2:
        raise ValueError("Model must return exactly [kernel, bias] weights")
    kernel, bias = weights
    if tuple(kernel.shape) != (FEATURE_DIM, 1) or tuple(bias.shape) != (1,):
        raise ValueError(
            f"Unexpected weight shapes: kernel={kernel.shape}, bias={bias.shape}"
        )
    trainable = sum(int(np.prod(weight.shape)) for weight in model.trainable_weights)
    if trainable != EXPECTED_PARAMETER_COUNT:
        raise ValueError(f"Expected {EXPECTED_PARAMETER_COUNT} trainable parameters, found {trainable}")


def export_weights_to_bundle(
    model: Any,
    *,
    threshold: float,
    round: int = 0,
    created_by: str = "training",
    notes: str = "",
) -> dict[str, Any]:
    """Convert Keras model weights to the canonical JSON bundle.

    Parameter order is fixed: ``kernel`` (2048, 1) flattened to 2048 values in
    bucket order 0..2047 first, then ``bias`` (1,) as one scalar.
    """
    assert_model_architecture(model)
    kernel, bias = model.get_weights()
    return build_bundle(
        kernel=np.asarray(kernel, dtype=np.float32).reshape(-1),
        bias=np.asarray(bias, dtype=np.float32).reshape(-1)[0],
        threshold=threshold,
        round=round,
        created_by=created_by,
        notes=notes,
    )


def load_bundle_into_model(bundle: object, learning_rate: float | None = None):
    """Load a validated canonical bundle into a fresh Keras model instance."""
    normalized = validate_bundle(bundle)
    model = build_model(learning_rate if learning_rate is not None else LEARNING_RATE_DEFAULT)
    kernel = np.asarray(normalized["weights"]["kernel"], dtype=np.float32).reshape(
        FEATURE_DIM, 1
    )
    bias = np.asarray([normalized["weights"]["bias"]], dtype=np.float32).reshape(1)
    model.set_weights([kernel, bias])
    return model


def predict_probabilities(model: Any, features: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Return a 1-D float64 array of p(scam) for a feature matrix."""
    matrix = np.asarray(features, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_DIM:
        raise ValueError(f"features must have shape [n, {FEATURE_DIM}]")
    if matrix.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    try:
        predictions = model.predict(matrix, batch_size=batch_size, verbose=0)
    except TypeError:  # pragma: no cover - compatibility with older Keras
        predictions = model.predict(matrix, batch_size=batch_size)
    return np.asarray(predictions, dtype=np.float64).reshape(-1)


def load_bundle_for_inference(bundle: object):
    """Build a fresh Keras model from a bundle and return ``(model, threshold)``."""
    normalized = validate_bundle(bundle)
    model = load_bundle_into_model(normalized)
    # Inference-only: rebuild without optimizer state by compiling a no-op loss.
    tf = _import_tensorflow()
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="binary_crossentropy")
    return model, float(normalized["threshold"])
