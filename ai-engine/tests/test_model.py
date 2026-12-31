"""TensorFlow/Keras architecture, canonical export and reload tests.

Skipped (not failed) when TensorFlow is not installed in the environment.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from ai_engine import model as model_module
from ai_engine.bundle import classify_probability, validate_bundle
from ai_engine.errors import BundleValidationError
from ai_engine.features import FEATURE_DIM, extract_features

tf = pytest.importorskip("tensorflow", reason="TensorFlow not installed; model tests NOT TESTED")

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"


def _synthetic_bundle() -> dict:
    return json.loads((GOLDEN_DIR / "synthetic_test_bundle.json").read_text(encoding="utf-8"))


def test_tensorflow_available_flag() -> None:
    assert model_module.tensorflow_available() is True


def test_build_model_matches_fixed_architecture() -> None:
    model = model_module.build_model()
    model_module.assert_model_architecture(model)
    # Keras 3 omits InputLayer from Sequential.layers; Keras 2 includes it.
    input_layers = [layer for layer in model.layers if layer.__class__.__name__ == "InputLayer"]
    dense_layers = [layer for layer in model.layers if isinstance(layer, tf.keras.layers.Dense)]
    assert len(dense_layers) == 1
    assert len(model.inputs) == 1
    assert model.inputs[0].name == "features"
    assert tuple(model.inputs[0].shape) == (None, FEATURE_DIM)
    assert model.inputs[0].dtype == "float32"
    if input_layers:
        assert len(model.layers) == 2
        assert input_layers[0].name == "features"
    else:
        assert len(model.layers) == 1
    dense_layer = dense_layers[0]
    assert dense_layer.name == "logit"
    assert dense_layer.units == 1
    assert dense_layer.activation.__name__ == "sigmoid"
    assert dense_layer.use_bias is True
    assert dense_layer.kernel.shape == (FEATURE_DIM, 1)
    assert dense_layer.bias.shape == (1,)
    assert model.count_params() == 2049
    assert sum(int(np.prod(w.shape)) for w in model.trainable_weights) == 2049
    # Only the Dense layer is trainable (InputLayer has no weights).
    assert len(model.trainable_weights) == 2
    assert len(model.non_trainable_weights) == 0
    # get_weights order is [kernel (2048,1), bias (1,)].
    kernel, bias = model.get_weights()
    assert kernel.shape == (FEATURE_DIM, 1) and bias.shape == (1,)
    assert kernel.dtype == np.float32 and bias.dtype == np.float32


def test_model_output_shape_and_sigmoid_range() -> None:
    model = model_module.build_model()
    rng = np.random.default_rng(42)
    features = rng.normal(size=(5, FEATURE_DIM)).astype(np.float32)
    output = model(features, training=False).numpy()
    assert output.shape == (5, 1)
    assert np.all(np.isfinite(output))
    assert np.all((output >= 0.0) & (output <= 1.0))
    # Zero input returns sigmoid(bias).
    zero = model.predict(np.zeros((1, FEATURE_DIM), dtype=np.float32), verbose=0)
    bias = float(model.get_weights()[1][0])
    assert abs(float(zero[0, 0]) - 1.0 / (1.0 + np.exp(-bias))) < 1e-6


def test_compile_configuration_is_fixed() -> None:
    model = model_module.build_model(learning_rate=0.01)
    config = model.get_compile_config()
    assert config["loss"] == "binary_crossentropy"
    optimizer_config = config["optimizer"]
    assert optimizer_config["class_name"] == "Adam"
    lr = optimizer_config["config"]["learning_rate"]
    if isinstance(lr, dict):
        lr = lr.get("config", {}).get("value", lr)
    assert float(lr) == pytest.approx(0.01)
    assert model_module.LEARNING_RATE_CANDIDATES == (0.01, 0.001)
    assert model_module.BATCH_SIZE == 64
    assert model_module.MAX_EPOCHS == 30
    assert model_module.EARLY_STOPPING_PATIENCE == 3
    assert model_module.RANDOM_SEED == 42


def test_assert_model_architecture_rejects_deviations() -> None:
    bad_units = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(FEATURE_DIM,), dtype="float32", name="features"),
            tf.keras.layers.Dense(2, activation="sigmoid", name="logit"),
        ]
    )
    with pytest.raises(ValueError):
        model_module.assert_model_architecture(bad_units)

    bad_activation = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(FEATURE_DIM,), dtype="float32", name="features"),
            tf.keras.layers.Dense(1, activation="linear", name="logit"),
        ]
    )
    with pytest.raises(ValueError, match="sigmoid"):
        model_module.assert_model_architecture(bad_activation)

    bad_name = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(FEATURE_DIM,), dtype="float32", name="features"),
            tf.keras.layers.Dense(1, activation="sigmoid", name="output"),
        ]
    )
    with pytest.raises(ValueError, match="logit"):
        model_module.assert_model_architecture(bad_name)

    no_bias = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(FEATURE_DIM,), dtype="float32", name="features"),
            tf.keras.layers.Dense(1, activation="sigmoid", use_bias=False, name="logit"),
        ]
    )
    with pytest.raises(ValueError, match="bias"):
        model_module.assert_model_architecture(no_bias)

    extra_layer = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(FEATURE_DIM,), dtype="float32", name="features"),
            tf.keras.layers.Dense(1, activation="sigmoid", name="logit"),
            tf.keras.layers.Dense(1, activation="sigmoid", name="second"),
        ]
    )
    with pytest.raises(ValueError, match="2 layers"):
        model_module.assert_model_architecture(extra_layer)


def test_seed_makes_initial_weights_reproducible() -> None:
    model_module.set_global_seed(42)
    first = model_module.build_model()
    first_weights = first.get_weights()
    model_module.set_global_seed(42)
    second = model_module.build_model()
    second_weights = second.get_weights()
    for left, right in zip(first_weights, second_weights):
        assert np.array_equal(left, right)


def test_export_weights_to_bundle_matches_canonical_format() -> None:
    model = model_module.load_bundle_into_model(_synthetic_bundle())
    bundle = model_module.export_weights_to_bundle(
        model, threshold=0.42, round=0, created_by="training", notes="unit test"
    )
    normalized = validate_bundle(bundle)
    assert normalized == bundle
    original = _synthetic_bundle()
    assert list(bundle.keys())[:8] == list(original.keys())[:8]
    assert list(bundle["weights"].keys()) == ["kernel", "bias"]
    assert bundle["format"] == "hoaxprotekt.linear-model"
    assert bundle["format_version"] == 1
    assert bundle["model_type"] == "logistic_regression"
    assert bundle["feature_spec_version"] == "hoaxprotekt-hash-v1"
    assert bundle["feature_dim"] == 2048
    assert bundle["dtype"] == "float32"
    assert bundle["threshold"] == 0.42
    assert len(bundle["weights"]["kernel"]) == 2048
    assert bundle["weights"]["kernel"] == original["weights"]["kernel"]
    assert bundle["weights"]["bias"] == original["weights"]["bias"]
    # Reordered/non-canonical weights are exported in canonical order.
    kernel, bias = model.get_weights()
    assert bundle["weights"]["kernel"][0] == float(np.float32(kernel[0, 0]))
    assert bundle["weights"]["kernel"][-1] == float(np.float32(kernel[-1, 0]))
    assert bundle["weights"]["bias"] == float(np.float32(bias[0]))
    assert "model_version" not in bundle


def test_export_rejects_non_canonical_model() -> None:
    tf_model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(FEATURE_DIM,), dtype="float32", name="features"),
            tf.keras.layers.Dense(2, activation="sigmoid", name="logit"),
        ]
    )
    with pytest.raises(ValueError):
        model_module.export_weights_to_bundle(tf_model, threshold=0.5)


def test_load_bundle_into_model_roundtrip_weights() -> None:
    original = _synthetic_bundle()
    model = model_module.load_bundle_into_model(original)
    kernel, bias = model.get_weights()
    expected_kernel = np.asarray(original["weights"]["kernel"], dtype=np.float32).reshape(2048, 1)
    expected_bias = np.asarray([original["weights"]["bias"]], dtype=np.float32)
    assert np.array_equal(kernel, expected_kernel)
    assert np.array_equal(bias, expected_bias)
    with pytest.raises(BundleValidationError):
        model_module.load_bundle_into_model({"format": "wrong"})


def test_bundle_loaded_tf_model_matches_reference_inference() -> None:
    golden = json.loads((GOLDEN_DIR / "inference_golden_vectors.json").read_text(encoding="utf-8"))
    bundle = _synthetic_bundle()
    tf_model, threshold = model_module.load_bundle_for_inference(bundle)
    assert threshold == bundle["threshold"] == golden["threshold"]
    assert tf_model.count_params() == 2049
    texts = [case["text"] for case in golden["cases"]]
    features = np.stack([extract_features(text) for text in texts], axis=0)
    probabilities = model_module.predict_probabilities(tf_model, features)
    assert probabilities.shape == (len(texts),)
    assert np.all(np.isfinite(probabilities))
    for case, probability in zip(golden["cases"], probabilities):
        assert abs(float(probability) - case["expected_probability"]) <= 1e-5, case["name"]
        label = classify_probability(float(probability), threshold)
        assert label == case["expected_label"], case["name"]
    # Empty input returns an empty probability array without calling model.
    assert model_module.predict_probabilities(tf_model, np.zeros((0, 2048), dtype=np.float32)).shape == (0,)
    with pytest.raises(ValueError, match="shape"):
        model_module.predict_probabilities(tf_model, np.zeros((2, 10), dtype=np.float32))


def test_predict_probabilities_is_seeded_and_deterministic_after_training_step() -> None:
    model = model_module.load_bundle_into_model(_synthetic_bundle())
    features = np.stack([extract_features("apply now, pay fee"), extract_features("")], axis=0)
    first = model_module.predict_probabilities(model, features)
    second = model_module.predict_probabilities(model, features)
    assert np.array_equal(first, second)
    # Float32 input is not mutated by inference.
    before = features.copy()
    model_module.predict_probabilities(model, features)
    assert np.array_equal(features, before)
