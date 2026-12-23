"""Circle parameterization and geometric measurements of mapped airfoils."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .joukowsky import joukowsky


@dataclass(frozen=True)
class AirfoilGeometry:
    """Mapped boundary and chordwise upper/lower surface measurements."""

    zeta: NDArray[np.complex128]
    w: NDArray[np.complex128]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    x_chord: NDArray[np.float64]
    upper_y: NDArray[np.float64]
    lower_y: NDArray[np.float64]
    thickness: NDArray[np.float64]
    camber: NDArray[np.float64]
    chord: float
    max_thickness: float
    thickness_ratio: float
    max_camber: float
    camber_ratio: float
    max_thickness_position: float
    max_camber_position: float
    leading_edge: complex
    trailing_edge: complex


def circle_boundary(
    center: complex, radius: float, a: float, n_points: int = 2000
) -> NDArray[np.complex128]:
    """Sample a circle passing through ``zeta=a`` using Euler's formula.

    The first point is exactly the trailing-edge critical point ``a``. The
    sampled circle is counter-clockwise and omits the duplicate closing point.
    """
    if radius <= 0:
        raise ValueError("radius must be positive.")
    if a <= 0:
        raise ValueError("a must be positive.")
    if n_points < 16:
        raise ValueError("n_points must be at least 16.")
    cusp_radius = abs(a - center)
    if not np.isclose(radius, cusp_radius, rtol=1e-9, atol=1e-12):
        raise ValueError(
            "The circle must pass through the Joukowsky critical point zeta=a."
        )
    cusp_angle = np.angle(a - center)
    theta = cusp_angle + 2.0 * np.pi * np.arange(n_points) / n_points
    return np.asarray(center + radius * np.exp(1j * theta), dtype=np.complex128)


def describe_airfoil(
    zeta: NDArray[np.complex128], a: float = 1.0
) -> AirfoilGeometry:
    """Map a sampled circle and measure chord, thickness, and camber.

    Upper and lower ordinates are interpolated at common physical x locations,
    avoiding a point-index comparison between differently parameterized sides.
    """
    mapped = joukowsky(zeta, a)
    x = np.asarray(mapped.real, dtype=float)
    y = np.asarray(mapped.imag, dtype=float)
    leading_index = int(np.argmin(x))
    x_le = float(x[leading_index])
    x_te = float(np.max(x))
    chord = x_te - x_le
    if chord <= 0:
        raise ValueError("Mapped boundary has a non-positive chord.")

    branch_one = np.arange(0, leading_index + 1)
    branch_two = np.concatenate(
        (np.arange(leading_index, len(x)), np.array([0], dtype=int))
    )
    x_chord = np.linspace(0.0, 1.0, 501)
    physical_x = x_le + x_chord * chord

    def interpolate_branch(indices: NDArray[np.int64]) -> NDArray[np.float64]:
        order = np.argsort(x[indices])
        return np.interp(physical_x, x[indices][order], y[indices][order])

    one = interpolate_branch(branch_one)
    two = interpolate_branch(branch_two)
    if np.mean(one - two) >= 0:
        upper_y, lower_y = one, two
    else:
        upper_y, lower_y = two, one

    thickness = np.maximum(upper_y - lower_y, 0.0)
    camber = 0.5 * (upper_y + lower_y)
    thickness_index = int(np.argmax(thickness))
    camber_index = int(np.argmax(np.abs(camber)))
    max_thickness = float(thickness[thickness_index])
    max_camber = float(camber[camber_index])
    leading_edge = complex(mapped[leading_index])
    trailing_edge = complex(joukowsky(np.asarray([a]), a)[0])
    return AirfoilGeometry(
        zeta=zeta,
        w=mapped,
        x=x,
        y=y,
        x_chord=x_chord,
        upper_y=upper_y,
        lower_y=lower_y,
        thickness=thickness,
        camber=camber,
        chord=float(chord),
        max_thickness=max_thickness,
        thickness_ratio=max_thickness / chord,
        max_camber=max_camber,
        camber_ratio=max_camber / chord,
        max_thickness_position=float(x_chord[thickness_index]),
        max_camber_position=float(x_chord[camber_index]),
        leading_edge=leading_edge,
        trailing_edge=trailing_edge,
    )

