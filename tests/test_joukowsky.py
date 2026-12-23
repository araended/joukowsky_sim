import numpy as np
import pytest

from joukowsky_sim.joukowsky import joukowsky, joukowsky_derivative


def test_mapping_and_analytic_derivative():
    points = np.array([0.5 + 0.4j, -0.3 + 0.8j])
    step = 1e-6
    numeric = (joukowsky(points + step) - joukowsky(points - step)) / (2 * step)
    assert np.allclose(numeric, joukowsky_derivative(points), atol=1e-8)
    assert joukowsky(1.0) == pytest.approx(2.0)


def test_critical_points_and_origin_singularity():
    assert joukowsky_derivative(1.0) == pytest.approx(0.0)
    assert joukowsky_derivative(-1.0) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="singular"):
        joukowsky(0.0)

