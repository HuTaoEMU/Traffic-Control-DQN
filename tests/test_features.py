"""Tests for original numerical logic, independent of SUMO installation."""

import math

import numpy as np
import pytest

from traffic_dqn.features import normalized_phase_age, queue_balance_reward


def test_phase_age_is_scaled_and_clipped():
    assert normalized_phase_age(0, 50) == 0.0
    assert normalized_phase_age(25, 50) == 0.5
    assert normalized_phase_age(75, 50) == 1.0
    assert normalized_phase_age(-5, 50) == 0.0


def test_invalid_reference_is_rejected():
    with pytest.raises(ValueError):
        normalized_phase_age(10, 0)


def test_balanced_queue_reward():
    # q=[0.2,0.4] -> mean=0.3, max=0.4: -(0.7*0.3+0.3*0.4)=-0.33
    assert math.isclose(queue_balance_reward([0.2, 0.4]), -0.33)
    assert queue_balance_reward([0, 0]) == 0.0
    assert queue_balance_reward([1, 1]) == -1.0
    assert queue_balance_reward([]) == 0.0


def test_overflow_and_nan_are_rejected():
    for queues in ([1.2, 0.0], [np.nan, 0.0]):
        with pytest.raises(ValueError):
            queue_balance_reward(queues)
