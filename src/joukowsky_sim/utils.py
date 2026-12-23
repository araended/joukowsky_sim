"""Shared deterministic baseline configuration and output paths."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    a: float = 1.0
    center: complex = -0.1 + 0.1j
    speed: float = 1.0
    density: float = 1.225
    alpha: float = 0.0
    n_points: int = 2000

    @property
    def radius(self) -> float:
        return abs(self.a - self.center)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
DATA = RESULTS / "data"
FIGURES = RESULTS / "figures"
REPORTS = RESULTS / "reports"

