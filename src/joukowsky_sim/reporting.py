"""Human-readable mathematical and numerical validation summaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .aerodynamics import lift_coefficient
from .circulation import kutta_circulation
from .geometry import circle_boundary, describe_airfoil
from .utils import ModelConfig


def write_summary(
    tables: dict[str, pd.DataFrame],
    validation: pd.DataFrame,
    reports_dir: Path,
) -> None:
    """Write model outputs, experiment findings, and validation status."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    config = ModelConfig()
    shape = describe_airfoil(
        circle_boundary(config.center, config.radius, config.a, config.n_points),
        config.a,
    )
    gamma = kutta_circulation(
        config.a, config.center, config.radius, config.speed, config.alpha
    )
    cl = lift_coefficient(gamma, config.speed, shape.chord)
    regression = tables["exp05_camber_lift"].iloc[0]
    fit = tables["exp06_angle_of_attack"].iloc[0]
    pressure = tables["exp07_pressure_analysis"]
    pressure_error = pressure["pressure_lift_difference"].abs().max()
    all_passed = bool(validation["passed"].all())
    lines = [
        "# Joukowsky simulator: numerical summary",
        "",
        "## Baseline configuration",
        "",
        f"- Circle center: `{config.center.real:+.3f} {config.center.imag:+.3f}i`",
        f"- Joukowsky parameter: `{config.a:.3f}`",
        f"- Circle radius: `{config.radius:.6f}`; boundary samples: `{config.n_points}`",
        f"- Incidence: `{config.alpha * 180 / 3.141592653589793:.2f}°`; freestream speed: `{config.speed:.3f}`",
        f"- Chord: `{shape.chord:.6f}`; maximum thickness: `{shape.max_thickness:.6f}` (`t/c={shape.thickness_ratio:.5f}`)",
        f"- Maximum signed camber: `{shape.max_camber:.6f}` (`f/c={shape.camber_ratio:.5f}`)",
        f"- Leading edge: `({shape.leading_edge.real:.6f}, {shape.leading_edge.imag:.6f})`; "
        f"trailing edge: `({shape.trailing_edge.real:.6f}, {shape.trailing_edge.imag:.6f})`",
        f"- Maximum thickness location: `x/c={shape.max_thickness_position:.4f}`; "
        f"maximum absolute camber location: `x/c={shape.max_camber_position:.4f}`",
        f"- Kutta circulation: `{gamma:.6f}`; lift coefficient: `{cl:.6f}`",
        "",
        "## Model conventions and equations",
        "",
        "The generating circle is `ζ(θ)=c+R exp(iθ)`, where Euler's formula gives "
        "`exp(iθ)=cos(θ)+i sin(θ)`. The real parameter `a>0` and `R=|a-c|` "
        "place the trailing-edge point `ζ=a` on the circle. The map is "
        "`w=ζ+a²/ζ`, with derivative `dw/dζ=1-a²/ζ²` and critical points `±a`.",
        "",
        "In circle-centered coordinates `q=ζ-c`, the complex potential is "
        "`W=U∞(e^(-iα)q + R²e^(iα)/q) + iΓ/(2π) log(q/R)`. Its derivative is "
        "`dW/dζ=U∞(e^(-iα)-R²e^(iα)/q²)+iΓ/(2πq)`. The Kutta condition "
        "`dW/dζ(a)=0` gives `Γ=4πU∞R sin(α-β)`, with `β=arg(a-c)`. Positive "
        "`Γ` is clockwise in this complex-potential convention and positive lift "
        "is defined as `L'=ρU∞Γ`; `CL=2Γ/(U∞c_chord)`. The mapped velocity uses "
        "`dW/dw=(dW/dζ)/(dw/dζ)` and the analytic limit at the trailing-edge cusp.",
        "",
        "Pressure is `Cp=1-|V|²/U∞²`. For a counter-clockwise mapped boundary, "
        "the pressure-force coefficients are `Cx=-(1/c)∮Cp dy` and "
        "`Cy=(1/c)∮Cp dx`; lift is projected normal to the freestream as "
        "`CL,p=-Cx sin(α)+Cy cos(α)`.",
        "",
        "## Experiment findings",
        "",
        f"- Experiment 2 compares resolutions 100–5000 against 20,000 points; "
        f"the 5,000-point chord relative error is "
        f"`{tables['exp02_convergence'].iloc[-1].chord_relative_error:.3e}`.",
        f"- Experiment 5 regresses lift on both camber and thickness: "
        f"`CL={regression.regression_intercept:.5f}"
        f"{regression.camber_coefficient:+.5f}(f/c)"
        f"{regression.thickness_coefficient:+.5f}(t/c)`, "
        f"with `R²={regression.r_squared:.5f}`.",
        f"- Experiment 6 fitted lift-curve slope: "
        f"`{fit.lift_curve_slope_fit:.5f} per radian`; fitted zero-lift angle "
        f"`{fit.zero_lift_angle_degrees_from_fit:.3f}°`.",
        f"- Experiment 7 maximum absolute pressure-integral/Kutta lift difference "
        f"over the selected angles: `{pressure_error:.4e}`.",
        "",
        "## Validation",
        "",
        f"Overall status: **{'PASS' if all_passed else 'FAIL'}** "
        f"({int(validation['passed'].sum())}/{len(validation)} checks passed).",
        "",
        "| Check | Measured value | Tolerance | Status |",
        "|---|---:|---:|:---:|",
    ]
    for row in validation.itertuples():
        lines.append(
            f"| {row.check} | {row.measured_value:.6e} | {row.tolerance:.6e} | "
            f"{'PASS' if row.passed else 'FAIL'} |"
        )
    lines += [
        "",
        "Agreement between the pressure integral and Kutta lift checks internal "
        "consistency only; it is not an independent experimental validation. "
        "The model is inviscid, incompressible, irrotational away from the imposed "
        "circulation, two-dimensional, and steady. It does not predict viscous "
        "separation, stall, compressibility, or real-world drag.",
        "",
    ]
    (reports_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")

