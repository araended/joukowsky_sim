"""Pressure coefficient and pressure-force integration."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def pressure_coefficient(
    velocity: ArrayLike, freestream_speed: float
) -> NDArray[np.float64]:
    """Compute ``Cp = 1 - |V|**2/U_inf**2``."""
    if freestream_speed <= 0:
        raise ValueError("freestream_speed must be positive.")
    values = np.asarray(velocity, dtype=np.complex128)
    return np.asarray(1.0 - np.abs(values) ** 2 / freestream_speed**2, dtype=float)


def pressure_lift_coefficient(
    x: ArrayLike, y: ArrayLike, cp: ArrayLike, chord: float, alpha: float = 0.0
) -> float:
    """Integrate pressure force normal to the freestream on a CCW boundary."""
    x_values = np.asarray(x, dtype=float)
    y_values = np.asarray(y, dtype=float)
    cp_values = np.asarray(cp, dtype=float)
    if (
        x_values.ndim != 1
        or y_values.shape != x_values.shape
        or cp_values.shape != x_values.shape
        or len(x_values) < 3
    ):
        raise ValueError("x, y, and cp must be matching one-dimensional boundary arrays.")
    if chord <= 0:
        raise ValueError("chord must be positive.")
    closed_x = np.concatenate((x_values, x_values[:1]))
    closed_y = np.concatenate((y_values, y_values[:1]))
    closed_cp = np.concatenate((cp_values, cp_values[:1]))
    force_x = -np.trapezoid(closed_cp, x=closed_y) / chord
    force_y = np.trapezoid(closed_cp, x=closed_x) / chord
    return float(-np.sin(alpha) * force_x + np.cos(alpha) * force_y)

