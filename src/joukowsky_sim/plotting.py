"""Publication-oriented PNG and PDF figures for all seven experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .geometry import circle_boundary, describe_airfoil
from .potential_flow import complex_potential
from .utils import ModelConfig

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)


def _save(fig: plt.Figure, directory: Path, name: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(directory / f"{name}.png", bbox_inches="tight")
    fig.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def create_figures(
    tables: dict[str, pd.DataFrame], figures_dir: Path
) -> None:
    """Create the requested geometry, convergence, flow, and analysis figures."""
    baseline = ModelConfig()
    circle = circle_boundary(
        baseline.center, baseline.radius, baseline.a, baseline.n_points
    )
    shape = describe_airfoil(circle, baseline.a)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(circle.real, circle.imag, color="tab:blue")
    axes[0].scatter([baseline.a], [0], color="black", s=18, label="Kutta point")
    axes[0].set(title="Generating circle", xlabel="Re(ζ)", ylabel="Im(ζ)")
    axes[0].axis("equal")
    axes[0].legend()
    axes[1].plot(shape.x, shape.y, color="tab:orange")
    axes[1].scatter(
        [shape.leading_edge.real, shape.trailing_edge.real],
        [shape.leading_edge.imag, shape.trailing_edge.imag],
        color=["tab:green", "tab:red"],
        label="Leading / trailing edge",
    )
    axes[1].set(title="Joukowsky airfoil", xlabel="x", ylabel="y")
    axes[1].axis("equal")
    _save(fig, figures_dir, "01_circle_and_airfoil")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(shape.x, shape.y, color="black", lw=1.5)
    ax.annotate("LE", (shape.leading_edge.real, shape.leading_edge.imag))
    ax.annotate("TE", (shape.trailing_edge.real, shape.trailing_edge.imag))
    ax.annotate(
        f"Chord = {shape.chord:.4f}",
        xy=(shape.leading_edge.real, shape.leading_edge.imag),
        xytext=(shape.leading_edge.real, shape.leading_edge.imag - 0.12),
        arrowprops={"arrowstyle": "<->"},
    )
    ax.set(title="Baseline geometric annotations", xlabel="x", ylabel="y")
    ax.axis("equal")
    _save(fig, figures_dir, "02_geometry_annotations")

    fig, ax = plt.subplots(figsize=(8, 4))
    for row in tables["exp03_center_variation"].itertuples():
        config = ModelConfig(center=complex(row.center_real, row.center_imag))
        geo = describe_airfoil(
            circle_boundary(config.center, config.radius, config.a, 1200), config.a
        )
        ax.plot(
            (geo.x - geo.leading_edge.real) / geo.chord,
            geo.y / geo.chord,
            label=f"b={row.center_imag:.2f}",
        )
    ax.set(title="Effect of circle-center variation", xlabel="x/c", ylabel="y/c")
    ax.axis("equal")
    ax.legend()
    _save(fig, figures_dir, "03_center_variation")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(shape.x_chord, shape.thickness / shape.chord, label="Thickness / chord")
    ax.plot(shape.x_chord, shape.camber / shape.chord, label="Camber / chord")
    ax.set(title="Baseline thickness and camber", xlabel="x/c", ylabel="Normalized ordinate")
    ax.legend()
    _save(fig, figures_dir, "04_thickness_camber")

    convergence = tables["exp02_convergence"]
    fig, ax = plt.subplots(figsize=(8, 4))
    for key in ("chord", "thickness_ratio", "camber_ratio", "lift_coefficient"):
        ax.loglog(
            convergence["n_points"],
            convergence[f"{key}_relative_error"],
            marker="o",
            label=key.replace("_", " "),
        )
    ax.set(title="Resolution convergence against N=20000", xlabel="Boundary samples", ylabel="Relative error")
    ax.legend()
    _save(fig, figures_dir, "05_convergence")

    parameters = tables["exp04_parameter_variation"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(parameters["a"], parameters["chord"], marker="o", label="Chord")
    axes[0].plot(parameters["a"], parameters["max_thickness"], marker="s", label="Thickness")
    axes[0].set(xlabel="Joukowsky parameter a", ylabel="Absolute length")
    axes[0].legend()
    axes[1].plot(parameters["a"], parameters["thickness_ratio"], marker="o", label="t/c")
    axes[1].plot(parameters["a"], parameters["camber_ratio"], marker="s", label="f/c")
    axes[1].set(xlabel="Joukowsky parameter a", ylabel="Chord-normalized ratio")
    axes[1].legend()
    fig.suptitle("Absolute scaling and normalized shape")
    _save(fig, figures_dir, "06_parameter_variation")

    regression = tables["exp05_camber_lift"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    scatter = axes[0].scatter(
        regression["camber_ratio"],
        regression["lift_coefficient"],
        c=regression["thickness_ratio"],
        cmap="viridis",
    )
    axes[0].set(xlabel="Camber ratio f/c", ylabel="Lift coefficient")
    fig.colorbar(scatter, ax=axes[0], label="Thickness ratio t/c")
    axes[1].scatter(regression["predicted_lift_coefficient"], regression["residual"])
    axes[1].axhline(0, color="black", lw=1)
    axes[1].set(xlabel="Predicted CL", ylabel="Residual", title=f"R²={regression.r_squared.iloc[0]:.4f}")
    _save(fig, figures_dir, "07_camber_lift_regression")

    lift_curve = tables["exp06_angle_of_attack"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(lift_curve["alpha_degrees"], lift_curve["lift_coefficient"], "o-", label="Joukowsky/Kutta")
    ax.plot(
        lift_curve["alpha_degrees"],
        lift_curve["thin_airfoil_lift_coefficient"],
        "--",
        label="Thin-airfoil theory",
    )
    ax.set(title="Lift coefficient versus angle of attack", xlabel="Angle of attack (degrees)", ylabel="CL")
    ax.legend()
    _save(fig, figures_dir, "08_lift_curve")

    pressure = tables["exp07_pressure_analysis"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, degree in zip(axes.flat, (0, 4, 8, 12)):
        subset = pressure[pressure.alpha_degrees == degree]
        for side, marker in (("upper", "-"), ("lower", "--")):
            side_data = subset[subset.side == side].sort_values("x_over_chord")
            ax.plot(side_data.x_over_chord, side_data.cp, marker, label=side)
        ax.set(title=f"α = {degree}°", xlabel="x/c", ylabel="Cp")
        ax.invert_yaxis()
    axes[0, 0].legend()
    _save(fig, figures_dir, "09_pressure_distribution")

    alpha = np.deg2rad(4.0)
    gamma = 4 * np.pi * baseline.speed * baseline.radius * np.sin(
        alpha - np.angle(baseline.a - baseline.center)
    )
    grid = np.linspace(-2.2, 2.2, 150)
    zx, zy = np.meshgrid(grid, grid)
    zeta = zx + 1j * zy
    outside = np.abs(zeta - baseline.center) >= baseline.radius
    nonzero = np.abs(zeta) > 1e-12
    valid = outside & nonzero
    safe_zeta = np.where(valid, zeta, baseline.a + 0j)
    physical = safe_zeta + baseline.a**2 / safe_zeta
    potential = complex_potential(
        safe_zeta,
        baseline.center,
        baseline.radius,
        baseline.speed,
        alpha,
        gamma,
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    stream = ax.tricontour(
        physical.real[valid],
        physical.imag[valid],
        potential.imag[valid],
        levels=32,
        colors="tab:blue",
        linewidths=0.65,
    )
    ax.plot(shape.x, shape.y, color="black", lw=2)
    ax.set(title="Mapped potential-flow streamlines (α=4°)", xlabel="x", ylabel="y")
    ax.axis("equal")
    ax.clabel(stream, inline=True, fontsize=7, fmt="%.1f")
    _save(fig, figures_dir, "10_potential_streamlines")

