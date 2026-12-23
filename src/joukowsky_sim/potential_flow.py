"""Uniform potential flow with circulation around an offset circle."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def complex_potential(
    zeta: ArrayLike,
    center: complex,
    radius: float,
    speed: float,
    alpha: float,
    circulation: float,
) -> NDArray[np.complex128]:
    """Complex potential in the circle plane, centered at ``center``."""
    points = np.asarray(zeta, dtype=np.complex128)
    q = points - center
    if radius <= 0 or speed <= 0:
        raise ValueError("radius and speed must be positive.")
    if np.any(q == 0):
        raise ValueError("The complex potential is singular at the circle center.")
    return (
        speed
        * (np.exp(-1j * alpha) * q + radius**2 * np.exp(1j * alpha) / q)
        + 1j * circulation / (2.0 * np.pi) * np.log(q / radius)
    )


def potential_derivative(
    zeta: ArrayLike,
    center: complex,
    radius: float,
    speed: float,
    alpha: float,
    circulation: float,
) -> NDArray[np.complex128]:
    """Return the analytic derivative ``dW/dzeta``."""
    points = np.asarray(zeta, dtype=np.complex128)
    q = points - center
    if radius <= 0 or speed <= 0:
        raise ValueError("radius and speed must be positive.")
    if np.any(q == 0):
        raise ValueError("The potential derivative is singular at the circle center.")
    return (
        speed
        * (np.exp(-1j * alpha) - radius**2 * np.exp(1j * alpha) / q**2)
        + 1j * circulation / (2.0 * np.pi * q)
    )


def transformed_velocity(
    zeta: ArrayLike,
    a: float,
    center: complex,
    radius: float,
    speed: float,
    alpha: float,
    circulation: float,
) -> NDArray[np.complex128]:
    """Return ``dW/dw=(dW/dzeta)/(dw/dzeta)`` in the mapped plane.

    At the trailing-edge cusp the quotient is evaluated by the analytic
    derivative limit. Any other zero of ``dw/dzeta`` on the sampled boundary
    is reported as an uncancelled mapping singularity.
    """
    points = np.asarray(zeta, dtype=np.complex128)
    if a <= 0 or radius <= 0 or speed <= 0:
        raise ValueError("a, radius, and speed must be positive.")
    if np.any(points == 0):
        raise ValueError("The Joukowsky map is singular at zeta = 0.")
    numerator = potential_derivative(
        points, center, radius, speed, alpha, circulation
    )
    denominator = 1.0 - a**2 / points**2
    result = np.empty(points.shape, dtype=np.complex128)
    cusp_mask = np.abs(points - a) <= 1e-10 * max(1.0, a)
    singular_mask = (np.abs(denominator) <= 1e-12) & ~cusp_mask
    if np.any(singular_mask):
        raise ValueError(
            "The mapped velocity is singular at a non-trailing-edge critical point."
        )
    regular_mask = ~cusp_mask
    result[regular_mask] = numerator[regular_mask] / denominator[regular_mask]

    if np.any(cusp_mask):
        q = a - center
        numerator_derivative = (
            2.0 * speed * radius**2 * np.exp(1j * alpha) / q**3
            - 1j * circulation / (2.0 * np.pi * q**2)
        )
        denominator_derivative = 2.0 * a**2 / a**3
        result[cusp_mask] = numerator_derivative / denominator_derivative
    return result

