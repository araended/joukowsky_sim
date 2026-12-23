"""Experiment 3: vary the circle's imaginary center coordinate."""

import pandas as pd

from ..aerodynamics import lift_coefficient
from ..circulation import kutta_circulation
from .common import geometry
from ..utils import ModelConfig


def run() -> pd.DataFrame:
    records = []
    for b in (0.05, 0.10, 0.15, 0.20):
        config = ModelConfig(center=-0.1 + 1j * b)
        shape = geometry(config)
        gamma = kutta_circulation(
            config.a, config.center, config.radius, config.speed, config.alpha
        )
        records.append(
            {
                "center_real": config.center.real,
                "center_imag": config.center.imag,
                "radius": config.radius,
                "chord": shape.chord,
                "max_thickness": shape.max_thickness,
                "thickness_ratio": shape.thickness_ratio,
                "max_camber": shape.max_camber,
                "camber_ratio": shape.camber_ratio,
                "circulation": gamma,
                "lift_coefficient": lift_coefficient(
                    gamma, config.speed, shape.chord
                ),
            }
        )
    return pd.DataFrame(records)

