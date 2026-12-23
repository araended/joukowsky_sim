"""Joukowsky airfoil geometry and ideal-flow research simulator."""

from .geometry import AirfoilGeometry, circle_boundary, describe_airfoil
from .joukowsky import joukowsky, joukowsky_derivative

__all__ = [
    "AirfoilGeometry",
    "circle_boundary",
    "describe_airfoil",
    "joukowsky",
    "joukowsky_derivative",
]

