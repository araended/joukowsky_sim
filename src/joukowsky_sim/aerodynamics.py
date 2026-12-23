"""Lift calculations and thin-airfoil comparison."""

from __future__ import annotations

import numpy as np


def lift_per_unit_span(density: float, speed: float, circulation: float) -> float:
    """Return ``L' = rho * U_inf * Gamma`` under this project's sign convention."""
    if density <= 0 or speed <= 0:
        raise ValueError("density and speed must be positive.")
    return float(density * speed * circulation)


def lift_coefficient(circulation: float, speed: float, chord: float) -> float:
    """Return ``CL = 2 * Gamma / (U_inf * chord)``."""
    if speed <= 0 or chord <= 0:
        raise ValueError("speed and chord must be positive.")
    return float(2.0 * circulation / (speed * chord))


def thin_airfoil_lift_coefficient(alpha: float, zero_lift_angle: float) -> float:
    """Classical small-angle thin-airfoil result ``2*pi*(alpha-alpha_L0)``."""
    return float(2.0 * np.pi * (alpha - zero_lift_angle))

