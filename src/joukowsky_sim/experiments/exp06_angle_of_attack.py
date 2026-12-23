"""Experiment 6: lift curve, Kutta circulation, and thin-airfoil comparison."""

import numpy as np
import pandas as pd

from ..aerodynamics import lift_coefficient, thin_airfoil_lift_coefficient
from ..circulation import kutta_circulation
from .common import geometry
from ..utils import ModelConfig


def run() -> pd.DataFrame:
    config = ModelConfig()
    shape = geometry(config)
    zero_lift_angle = float(np.angle(config.a - config.center))
    degrees = (-5, -2, 0, 2, 4, 6, 8, 10, 12, 15)
    records = []
    for degree in degrees:
        alpha = float(np.deg2rad(degree))
        gamma = kutta_circulation(
            config.a, config.center, config.radius, config.speed, alpha
        )
        cl = lift_coefficient(gamma, config.speed, shape.chord)
        records.append(
            {
                "alpha_degrees": degree,
                "alpha_radians": alpha,
                "circulation": gamma,
                "lift_coefficient": cl,
                "thin_airfoil_lift_coefficient": thin_airfoil_lift_coefficient(
                    alpha, zero_lift_angle
                ),
            }
        )
    data = pd.DataFrame(records)
    fit = np.polyfit(data["alpha_radians"], data["lift_coefficient"], 1)
    data["lift_curve_slope_fit"] = fit[0]
    data["zero_lift_angle_degrees_from_fit"] = np.rad2deg(-fit[1] / fit[0])
    data["zero_lift_angle_degrees_geometric"] = np.rad2deg(zero_lift_angle)
    return data

