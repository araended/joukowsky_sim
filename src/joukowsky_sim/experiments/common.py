"""Shared constructors used by the independent experiment modules."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..circulation import kutta_circulation
from ..geometry import AirfoilGeometry, circle_boundary, describe_airfoil
from ..potential_flow import transformed_velocity
from ..utils import ModelConfig


def geometry(config: ModelConfig, n_points: int | None = None) -> AirfoilGeometry:
    count = config.n_points if n_points is None else n_points
    boundary = circle_boundary(config.center, config.radius, config.a, count)
    return describe_airfoil(boundary, config.a)


def flow(
    config: ModelConfig, geometry_data: AirfoilGeometry, alpha: float | None = None
) -> tuple[float, np.ndarray]:
    incidence = config.alpha if alpha is None else alpha
    circulation = kutta_circulation(
        config.a, config.center, config.radius, config.speed, incidence
    )
    velocity = transformed_velocity(
        geometry_data.zeta,
        config.a,
        config.center,
        config.radius,
        config.speed,
        incidence,
        circulation,
    )
    return circulation, velocity


def config_with(config: ModelConfig, **changes: object) -> ModelConfig:
    return replace(config, **changes)

