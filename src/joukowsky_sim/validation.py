"""Numerical checks for the mathematical model and baseline configuration."""

from __future__ import annotations

import numpy as np

from .aerodynamics import lift_coefficient
from .circulation import kutta_circulation
from .geometry import circle_boundary, describe_airfoil
from .joukowsky import joukowsky, joukowsky_derivative
from .potential_flow import potential_derivative, transformed_velocity
from .pressure import pressure_coefficient, pressure_lift_coefficient
from .utils import ModelConfig


def run_validation(config: ModelConfig | None = None) -> list[dict[str, object]]:
    """Run deterministic equation, singularity, and convergence checks."""
    model = ModelConfig() if config is None else config
    boundary = circle_boundary(model.center, model.radius, model.a, 2000)
    shape = describe_airfoil(boundary, model.a)
    gamma = kutta_circulation(
        model.a, model.center, model.radius, model.speed, model.alpha
    )
    d_potential = potential_derivative(
        model.a, model.center, model.radius, model.speed, model.alpha, gamma
    )
    velocity = transformed_velocity(
        boundary,
        model.a,
        model.center,
        model.radius,
        model.speed,
        model.alpha,
        gamma,
    )
    cp = pressure_coefficient(velocity, model.speed)
    cl = lift_coefficient(gamma, model.speed, shape.chord)
    pressure_cl = pressure_lift_coefficient(
        shape.x, shape.y, cp, shape.chord, model.alpha
    )

    sample = np.array([0.3 + 0.7j, -0.5 + 0.4j])
    step = 1e-6
    numeric_derivative = (
        joukowsky(sample + step, model.a) - joukowsky(sample - step, model.a)
    ) / (2.0 * step)
    derivative_error = float(
        np.max(np.abs(numeric_derivative - joukowsky_derivative(sample, model.a)))
    )
    coarse = describe_airfoil(
        circle_boundary(model.center, model.radius, model.a, 1000), model.a
    )
    fine = describe_airfoil(
        circle_boundary(model.center, model.radius, model.a, 5000), model.a
    )
    convergence_error = abs(coarse.chord - fine.chord) / fine.chord

    check_alpha = np.deg2rad(12.0)
    check_gamma = kutta_circulation(
        model.a, model.center, model.radius, model.speed, check_alpha
    )
    check_velocity = transformed_velocity(
        boundary,
        model.a,
        model.center,
        model.radius,
        model.speed,
        check_alpha,
        check_gamma,
    )
    check_cp = pressure_coefficient(check_velocity, model.speed)
    high_alpha_pressure_cl = pressure_lift_coefficient(
        shape.x, shape.y, check_cp, shape.chord, check_alpha
    )
    high_alpha_kutta_cl = lift_coefficient(check_gamma, model.speed, shape.chord)

    results = [
        ("Euler circle radius", abs(abs(boundary[0] - model.center) - model.radius), 1e-12),
        ("Euler circle center", abs(np.mean(boundary) - model.center), 1e-10),
        ("Joukowsky analytical derivative", derivative_error, 1e-8),
        ("Critical point at +a", abs(joukowsky_derivative(model.a, model.a)), 1e-12),
        ("Critical point at -a", abs(joukowsky_derivative(-model.a, model.a)), 1e-12),
        ("Trailing-edge Kutta condition", abs(d_potential), 1e-10),
        (
            "Finite transformed velocity, Cp, and mapped coordinates",
            float(
                np.max(
                    np.abs(
                        np.concatenate(
                            (
                                velocity.reshape(-1),
                                cp.astype(np.complex128).reshape(-1),
                                shape.w.reshape(-1),
                            )
                        )
                    )
                )
            ),
            1e6,
        ),
        ("Pressure integration vs Kutta lift", abs(pressure_cl - cl), 2e-5),
        (
            "12-degree pressure lift projection",
            abs(high_alpha_pressure_cl - high_alpha_kutta_cl),
            2e-5,
        ),
        ("Chord resolution convergence", convergence_error, 1e-4),
        ("Finite geometric measurements", abs(shape.chord) + abs(shape.max_thickness), 1e6),
        (
            "Pressure coefficient identity",
            float(np.max(np.abs(cp - (1 - np.abs(velocity) ** 2 / model.speed**2)))),
            1e-12,
        ),
        ("Lift coefficient identity", abs(cl - 2 * gamma / (model.speed * shape.chord)), 1e-12),
    ]
    report: list[dict[str, object]] = []
    for name, value, tolerance in results:
        passed = bool(np.isfinite(value) and value <= tolerance)
        report.append(
            {
                "check": name,
                "measured_value": float(value),
                "tolerance": float(tolerance),
                "passed": passed,
            }
        )
    return report

