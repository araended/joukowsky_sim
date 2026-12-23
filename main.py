"""Run all reproducible Joukowsky geometry and flow experiments."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from joukowsky_sim.experiments import (
    exp01_geometry,
    exp02_convergence,
    exp03_center_variation,
    exp04_parameter_variation,
    exp05_camber_lift,
    exp06_angle_of_attack,
    exp07_pressure_analysis,
)
from joukowsky_sim.geometry import circle_boundary, describe_airfoil
from joukowsky_sim.plotting import create_figures
from joukowsky_sim.reporting import write_summary
from joukowsky_sim.utils import DATA, FIGURES, REPORTS, ModelConfig
from joukowsky_sim.validation import run_validation


def run_project() -> dict[str, pd.DataFrame]:
    """Run all experiments, export results, figures, and validation reports."""
    for directory in (DATA, FIGURES, REPORTS):
        directory.mkdir(parents=True, exist_ok=True)

    experiments = {
        "exp01_geometry": exp01_geometry.run,
        "exp02_convergence": exp02_convergence.run,
        "exp03_center_variation": exp03_center_variation.run,
        "exp04_parameter_variation": exp04_parameter_variation.run,
        "exp05_camber_lift": exp05_camber_lift.run,
        "exp06_angle_of_attack": exp06_angle_of_attack.run,
        "exp07_pressure_analysis": exp07_pressure_analysis.run,
    }
    tables = {name: experiment() for name, experiment in experiments.items()}
    for name, table in tables.items():
        table.to_csv(DATA / f"{name}.csv", index=False, float_format="%.12g")

    config = ModelConfig()
    shape = describe_airfoil(
        circle_boundary(config.center, config.radius, config.a, config.n_points),
        config.a,
    )
    pd.DataFrame(
        {
            "x_over_chord": shape.x_chord,
            "upper_y": shape.upper_y,
            "lower_y": shape.lower_y,
            "thickness": shape.thickness,
            "thickness_over_chord": shape.thickness / shape.chord,
            "camber": shape.camber,
            "camber_over_chord": shape.camber / shape.chord,
        }
    ).to_csv(DATA / "baseline_surface_distributions.csv", index=False)

    validation = pd.DataFrame(run_validation(config))
    validation.to_csv(DATA / "validation.csv", index=False)
    create_figures(tables, FIGURES)
    write_summary(tables, validation, REPORTS)
    if not validation["passed"].all():
        failed = validation.loc[~validation["passed"], "check"].tolist()
        raise RuntimeError(f"Numerical validation failed: {', '.join(failed)}")
    return tables


if __name__ == "__main__":
    results = run_project()
    print(
        f"Completed {len(results)} experiments. Results: {ROOT / 'results'}"
    )

