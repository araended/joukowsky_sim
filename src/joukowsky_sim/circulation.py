"""Circulation from the Joukowsky trailing-edge Kutta condition."""

from __future__ import annotations

import numpy as np


def kutta_circulation(
    a: float, center: complex, radius: float, speed: float, alpha: float
) -> float:
    """Return circulation satisfying ``dW/dzeta(a)=0``.

    Positive circulation is clockwise in the complex-potential convention used
    here; its positive lift is ``rho * U * Gamma``. ``alpha`` is positive
    incidence and is measured in radians.
    """
    if a <= 0 or radius <= 0 or speed <= 0:
        raise ValueError("a, radius, and speed must be positive.")
    if not np.isclose(abs(a - center), radius, rtol=1e-9, atol=1e-12):
        raise ValueError("Kutta circulation requires the circle to pass through a.")
    beta = float(np.angle(a - center))
    return float(4.0 * np.pi * speed * radius * np.sin(alpha - beta))

