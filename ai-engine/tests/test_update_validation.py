from __future__ import annotations

import numpy as np
import pytest

from ai_engine.update_validation import (
    MAX_UPDATE_EXAMPLES,
    ClientUpdateValidationError,
    validate_update_payload,
)
from ai_engine.features import FEATURE_DIM, FEATURE_SPEC_VERSION


def valid_payload():
    return {
        "format_version": 1,
        "round": 1,
        "client_id": "client-1",
        "model_id": "test-model-id",
        "num_examples": 50,
        "feature_spec_version": FEATURE_SPEC_VERSION,
        "weights": {"kernel": [0.0] * FEATURE_DIM, "bias": -3.4},
    }


def test_valid_payload_has_exact_contract_and_dimensions():
    result = validate_update_payload(valid_payload())
    assert len(result) == 7
    assert len(result["weights"]["kernel"]) == FEATURE_DIM
    assert isinstance(result["weights"]["bias"], float)


def test_accepts_maximum_num_examples_boundary():
    payload = valid_payload()
    payload["num_examples"] = MAX_UPDATE_EXAMPLES
    result = validate_update_payload(payload)
    assert result["num_examples"] == 1000


@pytest.mark.parametrize("field,value", [
    ("round", -1),
    ("num_examples", 0),
    ("num_examples", -5),
    ("num_examples", True),
    ("num_examples", MAX_UPDATE_EXAMPLES + 1),
    ("num_examples", 5000),
    ("feature_spec_version", "wrong-version"),
])
def test_rejects_invalid_metadata(field, value):
    payload = valid_payload()
    payload[field] = value
    with pytest.raises(ClientUpdateValidationError):
        validate_update_payload(payload)


def test_rejects_wrong_kernel_length():
    payload = valid_payload()
    payload["weights"]["kernel"] = [0.0] * (FEATURE_DIM - 1)
    with pytest.raises(ClientUpdateValidationError):
        validate_update_payload(payload)


def test_rejects_non_finite_kernel():
    payload = valid_payload()
    payload["weights"]["kernel"][3] = float("nan")
    with pytest.raises(ClientUpdateValidationError):
        validate_update_payload(payload)


def test_rejects_extra_fields_to_protect_backend_contract():
    payload = valid_payload()
    payload["password"] = "must-not-be-here"
    with pytest.raises(ClientUpdateValidationError):
        validate_update_payload(payload)
