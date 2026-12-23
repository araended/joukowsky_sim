# Joukowsky simulator: numerical summary

## Baseline configuration

- Circle center: `-0.100 +0.100i`
- Joukowsky parameter: `1.000`
- Circle radius: `1.104536`; boundary samples: `2000`
- Incidence: `0.00°`; freestream speed: `1.000`
- Chord: `4.033604`; maximum thickness: `0.478264` (`t/c=0.11857`)
- Maximum signed camber: `0.183333` (`f/c=0.04545`)
- Leading edge: `(-2.033604, 0.006081)`; trailing edge: `(2.000000, 0.000000)`
- Maximum thickness location: `x/c=0.2500`; maximum absolute camber location: `x/c=0.5040`
- Kutta circulation: `1.256637`; lift coefficient: `0.623084`

## Model conventions and equations

The generating circle is `ζ(θ)=c+R exp(iθ)`, where Euler's formula gives `exp(iθ)=cos(θ)+i sin(θ)`. The real parameter `a>0` and `R=|a-c|` place the trailing-edge point `ζ=a` on the circle. The map is `w=ζ+a²/ζ`, with derivative `dw/dζ=1-a²/ζ²` and critical points `±a`.

In circle-centered coordinates `q=ζ-c`, the complex potential is `W=U∞(e^(-iα)q + R²e^(iα)/q) + iΓ/(2π) log(q/R)`. Its derivative is `dW/dζ=U∞(e^(-iα)-R²e^(iα)/q²)+iΓ/(2πq)`. The Kutta condition `dW/dζ(a)=0` gives `Γ=4πU∞R sin(α-β)`, with `β=arg(a-c)`. Positive `Γ` is clockwise in this complex-potential convention and positive lift is defined as `L'=ρU∞Γ`; `CL=2Γ/(U∞c_chord)`. The mapped velocity uses `dW/dw=(dW/dζ)/(dw/dζ)` and the analytic limit at the trailing-edge cusp.

Pressure is `Cp=1-|V|²/U∞²`. For a counter-clockwise mapped boundary, the pressure-force coefficients are `Cx=-(1/c)∮Cp dy` and `Cy=(1/c)∮Cp dx`; lift is projected normal to the freestream as `CL,p=-Cx sin(α)+Cy cos(α)`.

## Experiment findings

- Experiment 2 compares resolutions 100–5000 against 20,000 points; the 5,000-point chord relative error is `8.432e-09`.
- Experiment 5 regresses lift on both camber and thickness: `CL=0.48366+13.67546(f/c)-0.04689(t/c)`, with `R²=1.00000`.
- Experiment 6 fitted lift-curve slope: `6.74907 per radian`; fitted zero-lift angle `-5.283°`.
- Experiment 7 maximum absolute pressure-integral/Kutta lift difference over the selected angles: `3.2870e-06`.

## Validation

Overall status: **PASS** (13/13 checks passed).

| Check | Measured value | Tolerance | Status |
|---|---:|---:|:---:|
| Euler circle radius | 0.000000e+00 | 1.000000e-12 | PASS |
| Euler circle center | 1.777224e-16 | 1.000000e-10 | PASS |
| Joukowsky analytical derivative | 1.039653e-10 | 1.000000e-08 | PASS |
| Critical point at +a | 0.000000e+00 | 1.000000e-12 | PASS |
| Critical point at -a | 0.000000e+00 | 1.000000e-12 | PASS |
| Trailing-edge Kutta condition | 1.353084e-16 | 1.000000e-10 | PASS |
| Finite transformed velocity, Cp, and mapped coordinates | 2.033613e+00 | 1.000000e+06 | PASS |
| Pressure integration vs Kutta lift | 9.341265e-07 | 2.000000e-05 | PASS |
| 12-degree pressure lift projection | 3.286974e-06 | 2.000000e-05 | PASS |
| Chord resolution convergence | 0.000000e+00 | 1.000000e-04 | PASS |
| Finite geometric measurements | 4.511868e+00 | 1.000000e+06 | PASS |
| Pressure coefficient identity | 0.000000e+00 | 1.000000e-12 | PASS |
| Lift coefficient identity | 0.000000e+00 | 1.000000e-12 | PASS |

Agreement between the pressure integral and Kutta lift checks internal consistency only; it is not an independent experimental validation. The model is inviscid, incompressible, irrotational away from the imposed circulation, two-dimensional, and steady. It does not predict viscous separation, stall, compressibility, or real-world drag.
