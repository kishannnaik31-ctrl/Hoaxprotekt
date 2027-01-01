"""Federated Averaging (FedAvg): only the maths, no database or web code."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from app.config import FEATURE_DIMENSION


@dataclass(frozen=True)
class ClientWeights:
    """One client's full local weights and the example count it reported."""

    client_id: str
    num_examples: int
    kernel: np.ndarray
    bias: float


def federated_average(updates: Sequence[ClientWeights]) -> tuple[np.ndarray, float]:
    """Return the float32 kernel and bias averaged by ``num_examples``.

    Sums use float64 in ascending client_id order, so the same updates always
    give the same result. Invalid input raises ValueError.
    """
    ordered = sorted(updates, key=lambda update: update.client_id)
    if not ordered:
        raise ValueError("there are no updates to average")
    if len({update.client_id for update in ordered}) != len(ordered):
        raise ValueError("a client appears more than once")

    # Kernel first, then the bias in the last position.
    weighted_sum = np.zeros(FEATURE_DIMENSION + 1, dtype=np.float64)
    total_examples = 0
    for update in ordered:
        if update.num_examples < 1:
            raise ValueError("num_examples must be at least 1")
        if np.shape(update.kernel) != (FEATURE_DIMENSION,):
            raise ValueError(f"the kernel must have {FEATURE_DIMENSION} values")
        weights = np.empty_like(weighted_sum)
        weights[:-1] = update.kernel
        weights[-1] = update.bias
        if not np.isfinite(weights).all():
            raise ValueError("weights must be finite")
        weighted_sum += update.num_examples * weights
        total_examples += update.num_examples

    # Adding 0.0 turns -0.0 into 0.0, as the model bundle contract requires.
    average = (weighted_sum / total_examples).astype(np.float32) + np.float32(0)
    if not np.isfinite(average).all():
        raise ValueError("the average is not finite")
    return average[:FEATURE_DIMENSION], float(average[FEATURE_DIMENSION])
