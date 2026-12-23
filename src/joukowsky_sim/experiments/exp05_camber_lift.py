"""Experiment 5: multivariable regression of lift on camber and thickness."""

import numpy as np
import pandas as pd

from ..aerodynamics import lift_coefficient
from ..circulation import kutta_circulation
from .common import geometry
from ..utils import ModelConfig


def run() -> pd.DataFrame:
    records = []
    for b in np.linspace(0.01, 0.25, 31):
        config = ModelConfig(center=-0.1 + 1j * float(b), alpha=np.deg2rad(4.0))
        shape = geometry(config)
        gamma = kutta_circulation(
            config.a, config.center, config.radius, config.speed, config.alpha
        )
        records.append(
            {
                "center_imag": b,
                "camber_ratio": shape.camber_ratio,
                "thickness_ratio": shape.thickness_ratio,
                "circulation": gamma,
                "lift_coefficient": lift_coefficient(
                    gamma, config.speed, shape.chord
                ),
            }
        )
    data = pd.DataFrame(records)
    design = np.column_stack(
        (
            np.ones(len(data)),
            data["camber_ratio"].to_numpy(),
            data["thickness_ratio"].to_numpy(),
        )
    )
    coefficients, _, _, _ = np.linalg.lstsq(
        design, data["lift_coefficient"].to_numpy(), rcond=None
    )
    predicted = design @ coefficients
    residuals = data["lift_coefficient"].to_numpy() - predicted
    total = np.sum((data["lift_coefficient"] - data["lift_coefficient"].mean()) ** 2)
    r_squared = 1.0 - float(np.sum(residuals**2) / total)
    data["predicted_lift_coefficient"] = predicted
    data["residual"] = residuals
    data["regression_intercept"] = coefficients[0]
    data["camber_coefficient"] = coefficients[1]
    data["thickness_coefficient"] = coefficients[2]
    data["r_squared"] = r_squared
    return data

