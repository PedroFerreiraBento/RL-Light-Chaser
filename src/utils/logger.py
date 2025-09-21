"""CSV logging utilities for Light Chaser runs."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class CsvLogger:
    path: Path
    writer: Optional[csv.DictWriter] = None

    def __post_init__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.path.exists()
        f = self.path.open("a", newline="", encoding="utf-8")
        fieldnames = [
            "episode",
            "step",
            "arm",
            "success",
            "reward",
            "policy",
            "epsilon",
        ]
        self.writer = csv.DictWriter(f, fieldnames=fieldnames)
        if new_file:
            self.writer.writeheader()
        # keep file handle
        self._fh = f

    def log_step(self, episode: int, step: int, arm: int, success: bool, reward: float, policy: str, epsilon: float):
        assert self.writer is not None
        self.writer.writerow(
            {
                "episode": episode,
                "step": step,
                "arm": arm,
                "success": int(bool(success)),
                "reward": float(reward),
                "policy": policy,
                "epsilon": float(epsilon),
            }
        )
        self._fh.flush()

    def close(self):
        try:
            self._fh.close()
        except Exception:
            pass
