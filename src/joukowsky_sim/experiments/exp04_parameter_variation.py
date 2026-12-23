"""Experiment 4: vary mapping scale while holding the circle center fixed."""

import pandas as pd

from ..aerodynamics import lift_coefficient
from ..circulation import kutta_circulation
from .common import geometry
from ..utils import ModelConfig


def run() -> pd.DataFrame:
    records = []
    fixed_center = -0.1 + 0.1j
    for a in (0.9, 1.0, 1.1, 1.2):
        config = ModelConfig(a=a, center=fixed_center)
        shape = geometry(config)
        gamma = kutta_circulation(
            config.a, config.center, config.radius, config.speed, config.alpha
        )
        records.append(
            {
                "a": a,
                "center_real": fixed_center.real,
                "center_imag": fixed_center.imag,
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

