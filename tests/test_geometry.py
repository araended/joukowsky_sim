import numpy as np
import pytest

from joukowsky_sim.geometry import circle_boundary, describe_airfoil


def test_euler_parameterizes_circle_and_starts_at_trailing_edge():
    center = -0.1 + 0.1j
    radius = abs(1 - center)
    circle = circle_boundary(center, radius, 1.0, 256)
    assert np.allclose(np.abs(circle - center), radius)
    assert circle[0] == pytest.approx(1.0 + 0j)


def test_airfoil_surfaces_have_finite_chordwise_geometry():
    center = -0.1 + 0.1j
    radius = abs(1 - center)
    geometry = describe_airfoil(circle_boundary(center, radius, 1.0, 1000), 1.0)
    assert geometry.chord > 0
    assert geometry.max_thickness > 0
    assert geometry.thickness_ratio > 0
    assert np.all(geometry.thickness >= 0)
    assert np.all(np.isfinite(geometry.camber))


def test_circle_must_pass_through_critical_point():
    with pytest.raises(ValueError, match="pass through"):
        circle_boundary(-0.1 + 0.1j, 1.0, 1.0)

