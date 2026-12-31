"""Tests for the FedAvg maths. All client weights are simulated."""

import math
from fractions import Fraction

import numpy as np
import pytest

from app.aggregation import ClientWeights, federated_average


def simulated(client_id, num_examples, value, bias=0.0):
    """A client whose kernel is one repeated number, or a full list."""
    kernel = np.full(2048, value) if np.isscalar(value) else np.array(value)
    return ClientWeights(client_id, num_examples, kernel.astype(np.float32), bias)


def simulated_group(count, seed=1):
    random = np.random.default_rng(seed)
    return [
        simulated(
            f"client_{index}",
            int(random.integers(1, 1001)),
            random.normal(0, 5, 2048),
            float(np.float32(random.normal(0, 5))),
        )
        for index in range(count)
    ]


def test_known_weighted_average():
    kernel, bias = federated_average(
        [
            simulated("a", 10, 1.0, bias=-1.0),
            simulated("b", 30, 2.0, bias=0.0),
            simulated("c", 60, 4.0, bias=5.0),
        ]
    )
    assert kernel.tolist() == [float(np.float32(3.1))] * 2048
    assert bias == float(np.float32(2.9))


def test_equal_counts_give_the_plain_average():
    kernel, bias = federated_average(
        [simulated("a", 7, 1.0, 1.0), simulated("b", 7, 2.0, 3.0)]
    )
    assert kernel.tolist() == [1.5] * 2048
    assert bias == 2.0


def test_bucket_order_is_preserved():
    first, second = np.arange(2048.0), np.arange(2048.0)[::-1]
    kernel, _ = federated_average([simulated("a", 3, first), simulated("b", 1, second)])
    assert kernel.tolist() == ((3 * first + second) / 4).tolist()


def test_kernel_and_bias_do_not_affect_each_other():
    kernel, bias = federated_average(
        [simulated("a", 1, 0.0, bias=8.0), simulated("b", 1, 0.0, bias=4.0)]
    )
    assert kernel.tolist() == [0.0] * 2048
    assert bias == 6.0


def test_identical_clients_return_the_same_weights():
    original = simulated_group(1)[0]
    clients = [
        ClientWeights(name, count, original.kernel, original.bias)
        for name, count in [("a", 10), ("b", 7), ("c", 983)]
    ]
    kernel, bias = federated_average(clients)
    assert np.array_equal(kernel, original.kernel)
    assert bias == original.bias


def test_result_matches_exact_arithmetic():
    clients = simulated_group(5)
    kernel, bias = federated_average(clients)
    total = sum(client.num_examples for client in clients)

    def exact(values):
        weighted = (c.num_examples * Fraction(float(v)) for c, v in zip(clients, values))
        return float(np.float32(float(sum(weighted) / total)))

    assert kernel.tolist() == [
        exact([client.kernel[index] for client in clients]) for index in range(2048)
    ]
    assert bias == exact([client.bias for client in clients])


def test_input_order_does_not_change_the_result():
    clients = simulated_group(50)
    kernel, bias = federated_average(clients)
    reversed_kernel, reversed_bias = federated_average(clients[::-1])
    assert kernel.tobytes() == reversed_kernel.tobytes()
    assert bias == reversed_bias


def test_result_is_float32_without_negative_zero():
    kernel, bias = federated_average([simulated("a", 1, -0.0, bias=-0.0)])
    assert kernel.dtype == np.float32
    assert not np.signbit(kernel).any()
    assert math.copysign(1, bias) == 1


def test_average_of_weights_at_the_limit_stays_at_the_limit():
    clients = [simulated(name, n, 100.0, 100.0) for name, n in [("a", 3), ("b", 989)]]
    kernel, bias = federated_average(clients)
    assert kernel.max() == 100.0
    assert bias == 100.0


def test_inputs_are_not_modified():
    client = simulated("a", 5, 1.5)
    before = client.kernel.copy()
    federated_average([client, simulated("b", 5, 9.0)])
    assert np.array_equal(client.kernel, before)


@pytest.mark.parametrize(
    ("clients", "message"),
    [
        ([], "no updates"),
        ([simulated("a", 1, 1.0), simulated("a", 1, 2.0)], "more than once"),
        ([simulated("a", 0, 1.0)], "num_examples"),
        ([simulated("a", -5, 1.0)], "num_examples"),
        ([simulated("a", 1, [1.0] * 2047)], "2048"),
        ([simulated("a", 1, [[1.0]] * 2048)], "2048"),
        ([simulated("a", 1, float("nan"))], "finite"),
        ([simulated("a", 1, float("inf"))], "finite"),
        ([simulated("a", 1, 1.0, bias=float("nan"))], "finite"),
    ],
)
def test_invalid_input_is_refused(clients, message):
    with pytest.raises(ValueError, match=message):
        federated_average(clients)
