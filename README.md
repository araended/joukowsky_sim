# Joukowsky airfoil simulator

This reproducible Python project studies how complex-number geometry, Euler's
formula, and the Joukowsky conformal map generate airfoil-like boundaries. The
potential-flow and lift calculations are applications of that mathematical
model, not experimental aerodynamic predictions.

Research-paper title:

> Pemodelan Airfoil dan Simulasi Aliran Fluida Menggunakan Aljabar Bilangan
> Kompleks, Rumus Euler, dan Pemetaan Joukowsky

## Mathematical model and derivation

### Complex numbers and Euler parameterization

A point in the circle plane is represented by `ζ=x+iy`. Euler's formula

`exp(iθ)=cos(θ)+i sin(θ)`

therefore parameterizes a circle with center `c` and radius `R` as

`ζ(θ)=c+R exp(iθ)`.

The real and imaginary parts are the Cartesian coordinates
`x=Re(c)+R cos(θ)` and `y=Im(c)+R sin(θ)`. The sampling starts at the angle
`arg(a-c)`, making `ζ=a` the first point and explicitly including the
trailing-edge critical point.

### Joukowsky transformation

The map and derivative are

`w(ζ)=ζ+a²/ζ`,     `dw/dζ=1-a²/ζ²`.

The critical points satisfy `dw/dζ=0`, hence `ζ=±a`; their images are `w=±2a`.
We require `a>0`, `R=|a-c|`, and a circle that passes through `ζ=a`. This
creates a trailing-edge cusp at `w=2a`. The second critical point is reported
as a potential mapping singularity if it lies on a sampled boundary without
the corresponding velocity cancellation. The singularity at `ζ=0` is never
regularized.

Airfoil chord is the difference between maximum and minimum mapped x. The
upper and lower branches are independently interpolated onto common
chord-normalized x coordinates. Thickness is their difference; camber is their
mean. Maximum thickness and maximum absolute camber, including their chordwise
locations, are reported.

### Circle-plane potential flow and Kutta condition

The circle-centered coordinate is `q=ζ-c`. With uniform speed `U∞`, positive
incidence `α` (radians), and circulation `Γ`, the chosen complex potential is

`W(ζ)=U∞[exp(-iα)q + R² exp(iα)/q] + iΓ/(2π) log(q/R)`.

Differentiation gives

`dW/dζ=U∞[exp(-iα)-R² exp(iα)/q²] + iΓ/(2πq)`.

Let `β=arg(a-c)`. Substitution of `ζ=a` and `R=|a-c|` into the trailing-edge
condition `dW/dζ(a)=0` yields

`Γ=4π U∞ R sin(α-β)`.

In this complex-potential convention positive `Γ` is clockwise, and lift is
defined positive as `L'=ρU∞Γ`; thus

`CL = L'/(0.5ρU∞²c) = 2Γ/(U∞c)`.

The physical-plane velocity uses the chain rule:

`dW/dw = (dW/dζ)/(dw/dζ)`.

At `ζ=a`, both numerator and denominator vanish. The implementation uses
their analytic derivative ratio for the finite cusp limit instead of clipping
or perturbing the singularity. An uncancelled zero of `dw/dζ` is an explicit
error. Pressure coefficient is `Cp=1-|V|²/U∞²`. For a counter-clockwise airfoil
boundary the pressure-force coefficients are `Cx=-(1/c)∮Cp dy` and
`Cy=(1/c)∮Cp dx`. Lift is projected normal to the freestream:
`CL,p=-Cx sin(α)+Cy cos(α)`. This is compared with Kutta/Joukowski lift at
nonzero as well as zero incidence.

## Assumptions and limitations

- Steady, two-dimensional, incompressible, inviscid potential flow.
- A prescribed uniform far-field flow and circulation; circulation is derived
  from the trailing-edge Kutta condition.
- The conformal map is used only outside the generating circle. Finite
  thickness, camber, and cusp behavior depend on its center and radius.
- The model does not resolve viscosity, boundary layers, separation, stall,
  compressibility, or drag.
- Pressure integration and Kutta lift use the same ideal-flow model, so their
  agreement is an internal-consistency check, not independent physical
  validation.
- The classical thin-airfoil comparison `CL=2π(α-α_L0)` is a small-angle,
  slender-section approximation; the zero-lift angle is compared with the
  geometric value `β`.

## Installation

Python 3.11 or newer is required.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Dependencies: NumPy, SciPy, Matplotlib, Pandas, and pytest. Run commands from
the repository root.

## Run the complete project

```powershell
python main.py
```

The deterministic workflow generates baseline geometry and flow data, executes
all seven experiments, runs numerical validation routines, exports CSV files,
creates PNG and PDF figures, and writes a research summary. Any failed
validation check causes a nonzero program failure after the reports have been
written.

Run the automated unit tests separately:

```powershell
python -m pytest
```

## Experiments

1. **Geometric transformation:** sample the circle, map it, locate leading and
   trailing edges, and calculate chord, thickness, camber, and ratios.
2. **Numerical convergence:** compare 100, 200, 500, 1000, 2000, and 5000
   boundary points to a 20,000-point reference.
3. **Circle-center variation:** set `c=-0.1+bi` for
   `b=0.05, 0.10, 0.15, 0.20` and compare shape, circulation, and lift.
4. **Map-parameter variation:** use `a=0.9, 1.0, 1.1, 1.2`, hold
   `c=-0.1+0.1i` fixed, and choose `R=|a-c|`. Both absolute dimensions and
   normalized shape are compared.
5. **Camber and lift:** vary the circle's imaginary center coordinate over a
   deterministic grid and fit `CL` against both camber ratio and thickness
   ratio. The CSV includes the fitted coefficients, R², predictions, and
   residuals; this avoids attributing thickness-related changes to camber
   alone.
6. **Angle of attack:** calculate circulation and lift for
   `-5, -2, 0, 2, 4, 6, 8, 10, 12, 15` degrees, compare thin-airfoil theory, and
   fit lift-curve slope and zero-lift angle.
7. **Pressure distribution:** compute upper/lower surface `Cp` for 0, 4, 8, and
   12 degrees and compare contour-integrated pressure lift with Kutta lift.

## Project structure

```text
src/joukowsky_sim/
  aerodynamics.py       lift coefficients and thin-airfoil comparison
  circulation.py        Kutta-condition circulation
  geometry.py           Euler circle and airfoil measurements
  joukowsky.py          conformal map and derivative
  plotting.py           ten publication-quality figures (PNG and PDF)
  potential_flow.py     complex potential and mapped velocity
  pressure.py           pressure coefficient and pressure integration
  reporting.py          mathematical and numerical summary
  validation.py         deterministic numerical validation
  experiments/          seven independent experiment modules
tests/                  focused pytest suite
results/data/            generated CSV tables
results/figures/         generated PNG and PDF figures
results/reports/         generated validation summary
main.py                  complete reproducible workflow
```

## Outputs

- Seven experiment tables: `results/data/exp01_geometry.csv` through
  `exp07_pressure_analysis.csv`.
- Baseline chordwise surface data and individual validation checks in
  `results/data/`.
- Ten plots, each saved as 300 dpi PNG and vector PDF, in `results/figures/`.
- `results/reports/summary.md` documents the equations, baseline results,
  regression, pressure consistency, and validation status.

The validation suite checks Euler circle construction, the analytical mapping
derivative against a finite difference, critical points, the Kutta condition,
finite transformed velocity, pressure and lift identities, geometric
convergence, and pressure-integrated lift consistency. These checks establish
mathematical and numerical consistency, not empirical aerodynamic accuracy.
