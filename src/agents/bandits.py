"""Simple Bernoulli multi-armed bandit controller for Light Chaser.

Provides a tiny controller to manage button pulls, sample success/failure,
update running estimates, and expose metrics for overlays.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Tuple

import numpy as np


@dataclass
class BanditMetrics:
    counts: List[int]
    means: List[float]
    total_reward: float
    ema_means: List[float]


class BernoulliBanditController:
    """K-armed Bernoulli bandit controller.

    Args:
        probs: List of success probabilities per arm (0..1)
        rng_seed: Optional seed for reproducibility
    """

    def __init__(self, probs: List[float], rng_seed: int | None = None, ema_alpha: float = 0.1):
        assert len(probs) > 0, "At least one arm required"
        self.probs = np.clip(np.array(probs, dtype=float), 0.0, 1.0)
        self.K = len(self.probs)
        self.counts = np.zeros(self.K, dtype=int)
        self.sums = np.zeros(self.K, dtype=float)  # sum of rewards per arm
        self.total_reward = 0.0
        self.rng = np.random.default_rng(rng_seed)
        # Exponential moving average of rewards per arm
        self.ema_alpha = float(ema_alpha)
        self.ema = np.zeros(self.K, dtype=float)

    def pull(self, arm: int) -> Tuple[bool, float]:
        """Pull an arm, return (success, reward).
        Reward = 1.0 on success, 0.0 on failure (Bernoulli).
        """
        assert 0 <= arm < self.K, "Invalid arm index"
        p = self.probs[arm]
        success = bool(self.rng.random() < p)
        r = 1.0 if success else 0.0
        # update stats
        self.counts[arm] += 1
        self.sums[arm] += r
        self.total_reward += r
        # EMA update
        self.ema[arm] = (1.0 - self.ema_alpha) * self.ema[arm] + self.ema_alpha * r
        return success, r

    def get_metrics(self) -> BanditMetrics:
        with np.errstate(divide="ignore", invalid="ignore"):
            means = np.divide(self.sums, self.counts, where=self.counts > 0)
        means = np.nan_to_num(means, nan=0.0).tolist()
        return BanditMetrics(
            counts=self.counts.tolist(),
            means=means,
            total_reward=float(self.total_reward),
            ema_means=self.ema.tolist(),
        )

    # ----- helpers for policies -----
    def total_steps(self) -> int:
        return int(self.counts.sum())

    def successes(self) -> np.ndarray:
        """Number of successes per arm (float sums are 0/1 so safe to round)."""
        return self.sums.copy()

    def failures(self) -> np.ndarray:
        return self.counts - self.sums
