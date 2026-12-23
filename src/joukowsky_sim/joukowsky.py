"""Complex Joukowsky mapping and its analytic derivative."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def joukowsky(zeta: ArrayLike, a: float = 1.0) -> NDArray[np.complex128]:
    """Map circle-plane points by ``w = zeta + a**2 / zeta``.

    The singularity at the origin is part of the mathematical map and is
    reported rather than silently regularized.
    """
    points = np.asarray(zeta, dtype=np.complex128)
    if a <= 0:
        raise ValueError("a must be positive.")
    if np.any(points == 0):
        raise ValueError("The Joukowsky map is singular at zeta = 0.")
    return points + a**2 / points


def joukowsky_derivative(
    zeta: ArrayLike, a: float = 1.0
) -> NDArray[np.complex128]:
    """Return ``dw/dzeta = 1 - a**2/zeta**2``."""
    points = np.asarray(zeta, dtype=np.complex128)
    if a <= 0:
        raise ValueError("a must be positive.")
    if np.any(points == 0):
        raise ValueError("The Joukowsky derivative is singular at zeta = 0.")
    return 1.0 - a**2 / points**2

