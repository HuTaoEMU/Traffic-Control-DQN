"""Original SUMO-RL observation and reward extensions.

    Requires installed SUMO-RL, SUMO_HOME and SUMO binaries.
    These are project code, not modifications to the upstream library.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces
from sumo_rl.environment.observations import DefaultObservationFunction

from .features import normalized_phase_age, queue_balance_reward

# Default observation plus one normalized time-since-phase-change value.
# Ordering: [phase one-hot, min_green, incoming densities, incoming queues, normalized_phase_age].
class PhaseAgeObservation(DefaultObservationFunction):
    def __call__(self) -> np.ndarray:
        original = super().__call__()
        age = normalized_phase_age(
            elapsed_seconds=self.ts.time_since_last_phase_change,
            reference_seconds=self.ts.max_green
        )
        return np.concatenate((original, np.asarray([age], dtype=np.float32)))

    def observation_space(self) -> spaces.Box:
        original = super().observation_space()
        return spaces.Box(
            low=np.concatenate([original.low, np.array([0.0], dtype=np.float32)]),
            high=np.concatenate([original.high, np.array([1.0], dtype=np.float32)]),
            dtype=np.float32
        )

# Reward a traffic signal based on normalized queues
def custom_queue_reward(traffic_signal) -> float:
    return queue_balance_reward(traffic_signal.get_lanes_queue(), mean_weight=0.7)
