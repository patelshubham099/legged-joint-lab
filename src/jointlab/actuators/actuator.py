"""Geared joint actuator = BLDC motor + reducer with compliance, backlash and friction.

Two-inertia model (all quantities referred to the *output* side):

- ``phi``  motor angle divided by gear ratio ``N`` (output-referred motor position)
- ``q``    output/link angle

::

    J_r phi_dd = N Kt i - tau_t - tau_f(phi_d, tau_t)
    tau_t      = k * dz(phi - q, b) + c * (phi_d - q_d)   (c only while engaged)
    tau_f      = (tau_c + (1 - eta) |tau_t|) tanh(phi_d / w_eps) + b_v phi_d

``J_r = N^2 (J_rotor + J_gear_in)`` is the reflected inertia, ``dz`` is a dead-zone of
total width ``b`` (backlash), and the load-dependent term reproduces the reducer's
mesh efficiency ``eta``. The motor current is limited by ``i_peak`` and the voltage /
back-EMF envelope.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

from .motor import MOTOR_LIBRARY, BLDCMotor


def deadzone(x: float | np.ndarray, width: float) -> float | np.ndarray:
    """Dead-zone of total ``width`` centred on zero."""
    h = 0.5 * width
    return np.where(x > h, x - h, np.where(x < -h, x + h, 0.0))


@dataclass(frozen=True)
class JointActuator:
    motor: BLDCMotor
    ratio: float
    efficiency: float = 0.95
    gear_input_inertia: float = 0.0  # extra input-side inertia (sun, carrier...) [kg m^2]
    stiffness: float = 4000.0  # output-side torsional stiffness [N m/rad]
    damping: float = 0.5  # transmission damping [N m s/rad]
    backlash: float = 0.0  # total output-side backlash [rad]
    coulomb_friction: float = 0.15  # output-referred [N m]
    viscous_friction: float = 0.02  # output-referred [N m s/rad]
    gearbox_mass: float = 0.25  # [kg]
    label: str = ""

    # ---- metrics -------------------------------------------------------------------
    @property
    def reflected_inertia(self) -> float:
        return self.ratio**2 * (self.motor.rotor_inertia + self.gear_input_inertia)

    @property
    def peak_torque(self) -> float:
        return self.efficiency * self.ratio * self.motor.peak_torque

    @property
    def continuous_torque(self) -> float:
        return self.efficiency * self.ratio * self.motor.cont_torque

    @property
    def max_speed(self) -> float:
        return self.motor.no_load_speed / self.ratio

    @property
    def mass(self) -> float:
        return self.motor.mass + self.gearbox_mass

    @property
    def torque_density(self) -> float:
        """Peak output torque per actuator mass [N m/kg]."""
        return self.peak_torque / self.mass

    @property
    def backdrive_torque(self) -> float:
        """Output torque needed to start back-driving [N m] (breakaway friction)."""
        return self.coulomb_friction

    @property
    def transmission_natural_frequency(self) -> float:
        """sqrt(k / J_r) [rad/s] - motor-side resonance against a locked output."""
        return float(np.sqrt(self.stiffness / self.reflected_inertia))

    def output_torque_envelope(self, speed_out: np.ndarray | float) -> np.ndarray:
        w = np.asarray(speed_out, dtype=float) * self.ratio
        return self.efficiency * self.ratio * self.motor.max_torque(w)

    # ---- model pieces --------------------------------------------------------------
    def transmission_torque(self, phi: float, q: float, phid: float, qd: float) -> float:
        delta = phi - q
        engaged = abs(delta) > 0.5 * self.backlash
        tau = self.stiffness * float(deadzone(delta, self.backlash))
        if engaged:
            tau += self.damping * (phid - qd)
        return tau

    def friction(self, phid: float, tau_t: float, w_eps: float = 0.05) -> float:
        tc = self.coulomb_friction + (1.0 - self.efficiency) * abs(tau_t)
        return tc * np.tanh(phid / w_eps) + self.viscous_friction * phid

    def saturate_current(self, i_cmd: float, phid: float) -> float:
        lo, hi = self.motor.current_limits(self.ratio * phid)
        return float(np.clip(i_cmd, lo, hi))

    def current_for_torque(self, tau_out: float) -> float:
        return tau_out / (self.ratio * self.motor.kt)

    def with_(self, **kw) -> JointActuator:
        return replace(self, **kw)


def make_actuator(
    motor: str | BLDCMotor = "outrunner-90mm", ratio: float = 9.0, **kw
) -> JointActuator:
    """Convenience constructor with a planetary-style default efficiency."""
    m = MOTOR_LIBRARY[motor] if isinstance(motor, str) else motor
    kw.setdefault("gear_input_inertia", 0.15 * m.rotor_inertia)
    kw.setdefault("label", f"{m.name} x {ratio:g}:1")
    return JointActuator(motor=m, ratio=ratio, **kw)


# --------------------------------------------------------------------------------------
# single-joint simulation (scipy ODE)
# --------------------------------------------------------------------------------------
@dataclass
class JointLoad:
    inertia: float = 0.02  # link inertia about the joint [kg m^2]
    mgl: float = 0.0  # gravity moment amplitude m*g*l [N m] (pendulum, q=0 hanging)
    damping: float = 0.0


@dataclass
class JointSimResult:
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    phi: np.ndarray
    q_ref: np.ndarray
    tau_t: np.ndarray
    current: np.ndarray
    tau_ext: np.ndarray
    meta: dict = field(default_factory=dict)


Mode = Literal["pid", "impedance"]


def simulate_joint(
    act: JointActuator,
    load: JointLoad | None = None,
    reference: Callable[[float], float] | None = None,
    t_end: float = 1.0,
    mode: Mode = "pid",
    kp: float = 300.0,
    ki: float = 50.0,
    kd: float = 8.0,
    external_torque: Callable[[float], float] | None = None,
    max_step: float = 2e-4,
    velocity_feedback: Literal["motor", "output"] = "motor",
) -> JointSimResult:
    """Simulate one actuator driving a load with PID (output position) or impedance control.

    ``impedance`` mode uses ``tau = kp (q_ref - q) - kd q_d`` (no integrator) so ``kp``
    is the rendered stiffness. Integrated with :func:`scipy.integrate.solve_ivp`.

    ``velocity_feedback="motor"`` takes the D-term from the (output-referred) motor
    encoder velocity - *collocated* damping, which is what keeps a compliant/backlashed
    transmission from rattling. ``"output"`` uses the link velocity (non-collocated).
    """
    load = load or JointLoad()
    ref = reference or (lambda t: 0.0)
    fext = external_torque or (lambda t: 0.0)
    jr = act.reflected_inertia

    def control(t: float, x: np.ndarray) -> tuple[float, float]:
        q, qd, _, phid, integ = x
        e = ref(t) - q
        vel = phid if velocity_feedback == "motor" else qd
        tau = kp * e - kd * vel + (ki * integ if mode == "pid" else 0.0)
        tau += load.mgl * np.sin(q)  # gravity feed-forward (model-based)
        i = act.saturate_current(act.current_for_torque(tau), phid)
        return i, e

    def rhs(t: float, x: np.ndarray) -> list[float]:
        q, qd, phi, phid, _ = x
        i, e = control(t, x)
        tau_t = act.transmission_torque(phi, q, phid, qd)
        phidd = (act.ratio * act.motor.kt * i - tau_t - act.friction(phid, tau_t)) / jr
        qdd = (tau_t - load.mgl * np.sin(q) - load.damping * qd + fext(t)) / load.inertia
        return [qd, qdd, phid, phidd, e if mode == "pid" else 0.0]

    sol = solve_ivp(
        rhs,
        (0.0, t_end),
        np.zeros(5),
        method="RK45",
        max_step=max_step,
        rtol=1e-6,
        atol=1e-9,
        dense_output=False,
    )
    t = sol.t
    x = sol.y
    cur = np.array([control(ti, x[:, k])[0] for k, ti in enumerate(t)])
    taut = np.array(
        [act.transmission_torque(x[2, k], x[0, k], x[3, k], x[1, k]) for k in range(len(t))]
    )
    return JointSimResult(
        t=t,
        q=x[0],
        qd=x[1],
        phi=x[2],
        q_ref=np.array([ref(ti) for ti in t]),
        tau_t=taut,
        current=cur,
        tau_ext=np.array([fext(ti) for ti in t]),
        meta={"mode": mode, "kp": kp, "ki": ki, "kd": kd, "actuator": act.label},
    )


def step_reference(amplitude: float = 0.5, t0: float = 0.05) -> Callable[[float], float]:
    return lambda t: amplitude if t >= t0 else 0.0


def sine_reference(amplitude: float = 0.3, freq_hz: float = 2.0) -> Callable[[float], float]:
    return lambda t: amplitude * np.sin(2 * np.pi * freq_hz * t)


def impact_torque(magnitude: float = 20.0, t0: float = 0.2, width: float = 0.005):
    return lambda t: magnitude if t0 <= t < t0 + width else 0.0
