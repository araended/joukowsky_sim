import numpy as np
import pytest

from joukowsky_sim.aerodynamics import lift_coefficient, lift_per_unit_span
from joukowsky_sim.pressure import pressure_coefficient


def test_pressure_and_lift_equations():
    velocity = np.array([1 + 0j, 2 + 0j])
    assert pressure_coefficient(velocity, 1.0) == pytest.approx([0.0, -3.0])
    gamma = 0.5
    assert lift_per_unit_span(2.0, 3.0, gamma) == pytest.approx(3.0)
    assert lift_coefficient(gamma, 2.0, 4.0) == pytest.approx(0.125)

