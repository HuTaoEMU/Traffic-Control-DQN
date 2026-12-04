"""Pure feature and reward calculations (independent of SUMO)."""

from __future__ import annotations

import numpy as np

# Time since last phase change scaled to [0, 1].
def normalized_phase_age(elapsed_seconds: float, reference_seconds: float) -> float:
    if reference_seconds <= 0:
        raise ValueError("reference_seconds must be positive")
    if not np.isfinite(elapsed_seconds):
        raise ValueError("elapsed_seconds must be finite")
    return float(np.clip(elapsed_seconds / reference_seconds, 0.0, 1.0))

# Reward a traffic signal based on normalized queues
def queue_balance_reward(queues: list[float] | np.ndarray, mean_weight: float = 0.7) -> float:
    if not 0.0 <= mean_weight <= 1.0:
        raise ValueError("mean_weight must be in [0, 1]")
    q = np.asarray(queues, dtype=np.float64)
    if q.ndim != 1:
        raise ValueError("queues must be one-dimensional")
    if q.size == 0:
        return 0.0
    if not np.all(np.isfinite(q)):
        raise ValueError("queues must contain finite numbers")
    if np.any(q < -1e-6) or np.any(q > 1.0 + 1e-6):
        raise ValueError("queues must be normalized to [0, 1]")
    q = np.clip(q, 0, 1)
    reward = -(mean_weight * float(np.mean(q)) + (1.0 - mean_weight) * float(np.max(q)))
    return float(reward)
