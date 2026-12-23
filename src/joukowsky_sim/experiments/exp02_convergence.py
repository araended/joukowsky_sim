"""Experiment 2: convergence of geometry and lift with boundary resolution."""

import numpy as np
import pandas as pd

from ..aerodynamics import lift_coefficient
from ..circulation import kutta_circulation
from .common import geometry
from ..utils import ModelConfig


def run() -> pd.DataFrame:
    config = ModelConfig()
    counts = [100, 200, 500, 1000, 2000, 5000]
    reference = geometry(config, 20000)
    reference_gamma = kutta_circulation(
        config.a, config.center, config.radius, config.speed, config.alpha
    )
    ref = {
        "chord": reference.chord,
        "max_thickness": reference.max_thickness,
        "thickness_ratio": reference.thickness_ratio,
        "max_camber": reference.max_camber,
        "camber_ratio": reference.camber_ratio,
        "lift_coefficient": lift_coefficient(
            reference_gamma, config.speed, reference.chord
        ),
    }
    records = []
    for count in counts:
        shape = geometry(config, count)
        values = {
            "chord": shape.chord,
            "max_thickness": shape.max_thickness,
            "thickness_ratio": shape.thickness_ratio,
            "max_camber": shape.max_camber,
            "camber_ratio": shape.camber_ratio,
            "lift_coefficient": lift_coefficient(
                reference_gamma, config.speed, shape.chord
            ),
        }
        record = {"n_points": count}
        for key, value in values.items():
            record[key] = value
            record[f"{key}_relative_error"] = abs(value - ref[key]) / max(
                abs(ref[key]), np.finfo(float).eps
            )
        records.append(record)
    return pd.DataFrame(records)

