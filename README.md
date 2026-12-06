# Legged Joint Lab

**From gear design to robot control: a 2-DOF robot leg whose actuators are sized from its own dynamics.**

[![CI](https://github.com/patelshubham099/legged-joint-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/patelshubham099/legged-joint-lab/actions/workflows/ci.yml)
[![Examples](https://github.com/patelshubham099/legged-joint-lab/actions/workflows/examples.yml/badge.svg)](https://github.com/patelshubham099/legged-joint-lab/actions/workflows/examples.yml)
[![Dashboard](https://github.com/patelshubham099/legged-joint-lab/actions/workflows/pages.yml/badge.svg)](https://patelshubham099.github.io/legged-joint-lab/)
![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

### ▶ [Live interactive dashboard](https://patelshubham099.github.io/legged-joint-lab/)

You can drag the leg's target, change the gear ratio, gains, backlash and friction, and push the
robot, all in the browser with nothing to install. The page also has interactive Plotly results
that CI generates from the Python models.

<p align="center">
  <img src="docs/images/leg_demo.gif" width="360" alt="2-DOF leg stepping on a treadmill under impedance control"/>
  <img src="docs/images/dashboard.png" width="440" alt="Web dashboard"/>
</p>

---

## Why this project

I design EV transmissions for a living: gear macro-geometry, tooth strength, mesh efficiency and
durability in Romax and KISSsoft, plus CVTs. Legged robots and collaborative arms run into the same
problem at the joint. The **reducer** in each actuator sets torque density, reflected inertia,
backdrivability, efficiency and impact tolerance, and through those it limits what the controller can
do. Proprioceptive leg actuators like the MIT Cheetah's use a single-stage planetary because a low
gear ratio keeps reflected inertia low. That low ratio is what lets the leg absorb impacts and control
force at high bandwidth without a force sensor (Wensing et al., 2017).

This repository puts the whole chain in one Python stack: **gear geometry → actuator → robot
dynamics → control and estimation → back to choosing the gearbox**. The leg's gait sets the joint
torque and speed demand. That demand picks the motor and gear ratio, the chosen ratio gets real
planetary tooth counts with an ISO 6336-style strength check, and the resulting actuators then run
the leg in closed loop.

## What's inside

| Concept | Module | Highlights |
|---|---|---|
| BLDC motor | `actuators/motor.py` | Kt/Ke, R, L, rotor inertia, torque-speed envelope (current and back-EMF limits), first-order thermal model |
| Planetary reducer | `actuators/planetary.py` | ratio; coaxial, equal-spacing assembly, neighbour and undercut rules; Niemann mesh-loss factor plus Willis efficiency (forward and back-drive); tooth-count search |
| Cycloidal drive | `actuators/cycloidal.py` | closed-form disc profile (pin radius, eccentricity), shortening coefficient, curvature-based undercut check, **CSV/DXF export** |
| Harmonic drive | `actuators/harmonic.py` | ratio, three-segment torsional stiffness (wind-up) |
| Gear strength | `actuators/gear_strength.py` | Lewis bending and ISO 6336-style Hertz contact stress, K_A/K_v/K_Hβ, safety factors, minimum face width |
| Actuator dynamics | `actuators/actuator.py` | two-inertia model: compliance, **backlash**, Coulomb, viscous and load-dependent friction, current saturation; scipy `solve_ivp`; PID and impedance; step, sine and impact inputs |
| Design-space sweep | `actuators/sweep.py` | ratio vs reflected inertia, peak/continuous torque, speed, efficiency, mass proxy, transparency; **Pareto front**; feasibility against a joint spec |
| Kinematics | `robot/kinematics.py` | FK, **analytic IK** (2- and 3-link), **damped-least-squares IK**, Jacobian and J̇, manipulability, condition number, singularities, velocity ellipse, force capability |
| Dynamics | `robot/dynamics.py` | **recursive Newton-Euler**, M(q), Christoffel C(q, q̇), g(q), forward dynamics, energy |
| Trajectories | `robot/trajectory.py` | cubic, quintic and **minimum-jerk** profiles, via-point splines, Cartesian lines, a periodic **stepping gait** with a half-sine ground-reaction-force profile |
| Control | `robot/control.py` | joint PID with gravity compensation, **computed torque** (with actuator armature), **task-space impedance** with operational-space inertia feed-forward, contact-force feed-forward |
| Estimation | `robot/estimation.py` | quantised encoders and IMU-like link gyros; per-joint constant-acceleration **Kalman filter** (Joseph form) vs a finite-difference baseline |
| Closed-loop sim | `robot/simulation.py` | RK4 plant at 5 kHz, 1 kHz control with zero-order hold, actuator models in the loop, penalty ground contact on a treadmill, push disturbances |
| **Actuator sizing** | `robot/sizing.py` | gait → IK → RNEA with ground-reaction force → per-joint demand (including the rotor's reflected inertia) → motor and ratio → planetary tooth counts → tooth-strength check |
| UI | `viz/web.py`, `viz/static/`, `ui/streamlit_app.py` | static GitHub Pages dashboard (JS live sim plus Plotly) and a local Streamlit app running the real models |

## Quickstart

```bash
git clone https://github.com/patelshubham099/legged-joint-lab.git
cd legged-joint-lab
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"                                 # numpy, scipy, matplotlib (+ pytest, ruff, plotly)

pytest                                                  # 66 physics and unit tests
python examples/05_leg_end_to_end.py                    # full pipeline, writes plots and a GIF to docs/images/
```

### Command line

```bash
jointlab size --config configs/leg_demo.toml           # size hip/knee actuators from the gait dynamics
jointlab simulate --controller impedance --plots --gif  # closed-loop leg simulation -> outputs/
jointlab sweep --motor outrunner-90mm --torque 18 --speed 12 --rms-torque 7 --plot sweep.png
jointlab planetary 6                                    # valid sun/planet/ring tooth counts near 6:1
jointlab cycloid-profile --pins 16 --e 1.2 --dxf disc.dxf --csv disc.csv
jointlab build-site --out public                        # static dashboard (needs the [web] extra)
```

`actuator-design` is an alias of `jointlab`. All parameters of the end-to-end demo live in
[`configs/leg_demo.toml`](configs/leg_demo.toml).

### Interactive apps

- **Web (no install):** <https://patelshubham099.github.io/legged-joint-lab/>. The GitHub Actions
  workflow [`pages.yml`](.github/workflows/pages.yml) rebuilds it on every push to `main`.
- **Local Streamlit app** running the real Python models:
  ```bash
  pip install -e ".[app]"
  streamlit run app.py          # or: jointlab app
  ```

## Results

All figures below come from the `examples/` scripts. CI runs them on every push and uploads the plots
as build artifacts.

**1. Joint demand → actuator selection.** Inverse dynamics of the stepping gait, including the
ground-reaction force of a 2.5 kg body share and a 1.5× torque margin, gives each joint's
torque-speed points. The sizing step prefers quasi-direct drive: the lightest motor that meets the
demand with a single planetary stage, at the feasible ratio with the lowest reflected inertia. With
the defaults this gives a **hip with a 60 mm outrunner at 5.5:1** and a **knee with a 90 mm outrunner
at 7.5:1** (single stage, Zs/Zp/Zr = 16/44/104). Both pass the tooth-strength check (S_F ≥ 1.4,
S_H ≥ 1.0).

![actuator sizing](docs/images/actuator_sizing.png)

**2. Gear-ratio trade-off.** Peak torque grows with N, but reflected inertia grows with N². Each
added planetary stage costs efficiency. The recommended ratio is the smallest one on the Pareto
front that meets the joint spec.

![ratio sweep](docs/images/ratio_sweep.png)

**3. Closed loop with hardware in the loop.** Under task-space impedance control the foot tracks a
stepping gait on a treadmill to about 2 mm RMS. A 25 N push at 1.6 s is rejected, and the actuators
include compliance, friction and current limits, with the controller reading only noisy, quantised
sensors.

![tracking](docs/images/leg_tracking.png)

![controller comparison](docs/images/controller_comparison.png)

**4. State estimation.** A 4096-count encoder plus gyros, fused with a constant-acceleration Kalman
filter, gives a velocity estimate roughly 10× less noisy than finite differences. That matters,
because feeding the noisy D-term into a compliant transmission excites its resonance.

![estimation](docs/images/state_estimation.png)

**5. Single actuator and backlash.** With 1° of backlash, a D-term on *link* velocity
(non-collocated) makes the gear rattle at about 150 N·m. Damping from the *motor* encoder
(collocated) is clean. In impedance mode the actuator absorbs a 15 N·m impact and returns to rest.

![single actuator](docs/images/single_actuator.png)

**6. Reducer geometry.** A cycloidal disc profile with the undercut check, exported to DXF and CSV in
[`docs/cad/`](docs/cad), and the leg workspace coloured by manipulability.

<p>
<img src="docs/images/cycloid_profile.png" width="62%"/> <img src="docs/images/workspace.png" width="35%"/>
</p>

## Key equations and assumptions

**Actuator (output-referred, two-inertia):**


```math
J_r\ddot\varphi = N K_t i - \tau_t - \tau_f,\qquad \tau_t = k\,\mathrm{dz}(\varphi-q,\,b) + c(\dot\varphi-\dot q),\qquad J_r = N^2 (J_\text{rotor}+J_\text{gear})
```



```math
\tau_f = \big(\tau_c + (1-\eta)\lvert\tau_t\rvert\big)\tanh(\dot\varphi/\omega_\epsilon) + b_v\dot\varphi,\qquad |i|\le I_\text{pk},\; |i|R + K_e|\omega| \le V
```


**Planetary (ring fixed, sun in, carrier out):** $i = 1 + Z_r/Z_s$, $Z_r = Z_s + 2Z_p$,
$(Z_s+Z_r)/n_p\in\mathbb{Z}$, $(Z_s+Z_p)\sin(\pi/n_p) > Z_p+2$.
Mesh efficiency $\eta_m = 1-\mu H_V$ with $H_V = \pi(1/z_1 \pm 1/z_2)(1-\varepsilon_\alpha+\varepsilon_1^2+\varepsilon_2^2)$.
Train efficiency $\eta = (1+k\eta_0)/(1+k)$ and back-drive efficiency $\eta_b = (1+k)/(1+k/\eta_0)$
with $k = Z_r/Z_s$, $\eta_0 = \eta_{sp}\eta_{pr}$, times $(1-\text{bearing/churning losses})$.

**Cycloidal disc** ($N$ pins, $R$, $R_r$, $E$):
$\psi = \mathrm{atan2}(\sin((1-N)t),\  R/(EN) - \cos((1-N)t))$,
$x = R\cos t - R_r\cos(t+\psi) - E\cos Nt$, $y = -R\sin t + R_r\sin(t+\psi) + E\sin Nt$; ratio $N-1$.
The profile is valid if $EN/R<1$ and $R_r < \rho_\text{min,convex}$ of the pitch curve.

**Gear strength (simplified ISO 6336 structure):**
$\sigma_F = F_t K_A K_v K_{F\beta}/(b\ m\ Y)$ (Lewis Y),
$\sigma_H = Z_H Z_E Z_\varepsilon\sqrt{\tfrac{F_t}{b d_1}\tfrac{u\pm1}{u}}\sqrt{K_A K_v K_{H\beta}}$,
$S_F = 2\sigma_{F\lim}/\sigma_F$, $S_H = \sigma_{H\lim}/\sigma_H$. Life factors are 1 and the
material limits are indicative. **This is a screening tool, not a certified rating.**

**Robot:** $M(q)\ddot q + C(q,\dot q)\dot q + g(q) = \tau + J^\top F$ (RNEA; Christoffel C, so
$\dot M - 2C$ is skew-symmetric, which a test checks). Impedance control:
$\tau = J^\top\big(K(x_d-x) + D(\dot x_d-\dot x) + \Lambda(\ddot x_d - \dot J\dot q) - f_d\big) + g(q)$.

**Main simplifications:** a planar, fixed-hip leg on a treadmill stand (no floating base); an ideal
current loop; penalty contact; gear-loss and mass models that are first-order estimates; motor
parameters in [`MOTOR_LIBRARY`](src/jointlab/actuators/motor.py) that are illustrative round numbers,
not datasheet values for any product.

## Project layout

```
src/jointlab/
  actuators/   motor, gear_geometry, planetary, cycloidal, harmonic, gear_strength, actuator, sweep
  robot/       model, kinematics, dynamics, trajectory, control, estimation, simulation, sizing
  viz/         plots (matplotlib), animate (GIF), web (Plotly + static JS dashboard in static/)
  ui/          streamlit_app
  demo.py      end-to-end pipeline used by the CLI, examples, dashboard and app
  cli.py       `jointlab` / `actuator-design` entry point
examples/      01_gear_design … 05_leg_end_to_end
tests/         physics checks: FK/IK round trips, Jacobian vs finite differences, RNEA vs Lagrangian,
               energy conservation, M-2C skew symmetry, controller convergence, KF vs FD, sizing feasibility …
configs/       leg_demo.toml
.github/workflows/  ci.yml (ruff, mypy, pytest 3.10-3.12 + coverage), examples.yml (plots artifact), pages.yml
```

## Roadmap

- Floating-base hopping (a SLIP-like body) on top of the same leg and actuator models
- A thin ROS 2 (`rclpy`) bridge that publishes `sensor_msgs/JointState` from the simulator
- Profile-shifted gears, planet load sharing and tooth-root fatigue life (S-N curves)
- Cycloidal drive torque ripple and lost-motion analysis with pin-hole modifications

## References

- P. M. Wensing, A. Wang, S. Seok, D. Otten, J. Lang, S. Kim, "Proprioceptive Actuator Design in the MIT Cheetah: Impact Mitigation and High-Bandwidth Physical Interaction for Dynamic Legged Robots," *IEEE Transactions on Robotics*, 33(3):509–522, 2017. doi:10.1109/TRO.2016.2640183
- S. Seok et al., "Design Principles for Energy-Efficient Legged Locomotion and Implementation on the MIT Cheetah Robot," *IEEE/ASME Transactions on Mechatronics*, 20(3):1117–1129, 2015.
- N. Hogan, "Impedance Control: An Approach to Manipulation," Parts I–III, *ASME J. Dynamic Systems, Measurement, and Control*, 107(1):1–24, 1985.
- T. Flash, N. Hogan, "The Coordination of Arm Movements: An Experimentally Confirmed Mathematical Model," *J. Neuroscience*, 5(7):1688–1703, 1985.
- T. Yoshikawa, "Manipulability of Robotic Mechanisms," *Int. J. Robotics Research*, 4(2):3–9, 1985.
- R. E. Kalman, "A New Approach to Linear Filtering and Prediction Problems," *J. Basic Engineering*, 82(1):35–45, 1960.
- R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer, 2008.
- K. M. Lynch, F. C. Park, *Modern Robotics: Mechanics, Planning, and Control*, Cambridge University Press, 2017.
- B. Siciliano, L. Sciavicco, L. Villani, G. Oriolo, *Robotics: Modelling, Planning and Control*, Springer, 2009.
- ISO 6336-1/-2/-3:2019, *Calculation of load capacity of spur and helical gears*.
- R. G. Budynas, J. K. Nisbett, *Shigley's Mechanical Engineering Design* (Lewis form factor table).
- G. Niemann, H. Winter, *Maschinenelemente, Band II*, Springer (gear loss factor H_V).

## License

[MIT](LICENSE) © 2026 Shubham Patel
