"""Experiment 7: surface pressure curves and pressure-integrated lift."""

import numpy as np
import pandas as pd

from ..aerodynamics import lift_coefficient
from ..circulation import kutta_circulation
from ..geometry import circle_boundary, describe_airfoil
from ..potential_flow import transformed_velocity
from ..pressure import pressure_coefficient, pressure_lift_coefficient
from ..utils import ModelConfig


def run() -> pd.DataFrame:
    config = ModelConfig()
    shape = describe_airfoil(
        circle_boundary(config.center, config.radius, config.a, config.n_points),
        config.a,
    )
    x_fraction = (shape.x - shape.leading_edge.real) / shape.chord
    camber_at_points = np.interp(x_fraction, shape.x_chord, shape.camber)
    records = []
    for degree in (0, 4, 8, 12):
        alpha = float(np.deg2rad(degree))
        gamma = kutta_circulation(
            config.a, config.center, config.radius, config.speed, alpha
        )
        velocity = transformed_velocity(
            shape.zeta,
            config.a,
            config.center,
            config.radius,
            config.speed,
            alpha,
            gamma,
        )
        cp = pressure_coefficient(velocity, config.speed)
        cl_kutta = lift_coefficient(gamma, config.speed, shape.chord)
        cl_pressure = pressure_lift_coefficient(
            shape.x, shape.y, cp, shape.chord, alpha
        )
        side = np.where(shape.y >= camber_at_points, "upper", "lower")
        for index in range(len(shape.x)):
            records.append(
                {
                    "alpha_degrees": degree,
                    "side": side[index],
                    "x_over_chord": x_fraction[index],
                    "x": shape.x[index],
                    "y": shape.y[index],
                    "cp": cp[index],
                    "circulation": gamma,
                    "lift_coefficient_kutta": cl_kutta,
                    "lift_coefficient_pressure": cl_pressure,
                    "pressure_lift_difference": cl_pressure - cl_kutta,
                }
            )
    return pd.DataFrame(records)

