import numpy as np
import pytest

from joukowsky_sim.circulation import kutta_circulation
from joukowsky_sim.geometry import circle_boundary
from joukowsky_sim.potential_flow import potential_derivative, transformed_velocity


def test_kutta_condition_and_transformed_velocity_are_finite():
    a = 1.0
    center = -0.1 + 0.1j
    radius = abs(a - center)
    speed = 1.0
    alpha = np.deg2rad(4)
    gamma = kutta_circulation(a, center, radius, speed, alpha)
    derivative = potential_derivative(a, center, radius, speed, alpha, gamma)
    assert derivative == pytest.approx(0j, abs=1e-12)
    boundary = circle_boundary(center, radius, a, 400)
    velocity = transformed_velocity(
        boundary, a, center, radius, speed, alpha, gamma
    )
    assert np.all(np.isfinite(velocity))


def test_inconsistent_circle_is_rejected():
    with pytest.raises(ValueError, match="pass through"):
        kutta_circulation(1.0, -0.1 + 0.1j, 1.0, 1.0, 0.0)

