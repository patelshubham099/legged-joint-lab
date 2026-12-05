"""Brushless DC (BLDC / PMSM) motor model.

Simplified, steady-state + first-order thermal model in SI units, viewed from the
q-axis (torque-producing) current. For a sinusoidally commutated PMSM in SI units the
torque constant ``Kt`` [N m/A] and back-EMF constant ``Ke`` [V s/rad] are numerically
equal, which is assumed here.

Assumptions
-----------
- Ideal current loop (current bandwidth >> mechanical bandwidth).
- Voltage limit: ``|i| * R + Ke * |w| <= V_bus`` (per-phase details lumped into ``R``).
- Single-node thermal model: ``C_th dT/dt = i^2 R - (T - T_amb) / R_th``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class BLDCMotor:
    """Lumped BLDC motor parameters (all SI)."""

    name: str
    kt: float  # torque constant [N m / A]
    resistance: float  # terminal-equivalent resistance [ohm]
    inductance: float  # [H]
    rotor_inertia: float  # [kg m^2]
    v_bus: float  # supply voltage [V]
    i_peak: float  # peak current [A]
    i_cont: float  # continuous (thermally rated) current [A]
    mass: float  # [kg]
    r_th: float = 2.0  # winding-to-ambient thermal resistance [K/W]
    c_th: float = 60.0  # winding thermal capacitance [J/K]
    t_max: float = 120.0  # max winding temperature [degC]

    @property
    def ke(self) -> float:
        """Back-EMF constant [V s/rad] (equal to kt in SI)."""
        return self.kt

    @property
    def peak_torque(self) -> float:
        return self.kt * self.i_peak

    @property
    def cont_torque(self) -> float:
        return self.kt * self.i_cont

    @property
    def no_load_speed(self) -> float:
        """No-load speed [rad/s] at the bus voltage."""
        return self.v_bus / self.ke

    @property
    def electrical_time_constant(self) -> float:
        return self.inductance / self.resistance

    @property
    def motor_constant(self) -> float:
        """Km = Kt / sqrt(R) [N m / sqrt(W)] - torque per square-root of copper loss."""
        return self.kt / np.sqrt(self.resistance)

    def max_torque(self, speed: ArrayLike) -> np.ndarray:
        """Torque envelope [N m] vs. rotor speed [rad/s] (motoring quadrant).

        ``min(Kt*I_peak, Kt*(V - Ke*|w|)/R)``, clipped at zero.
        """
        w = np.abs(np.asarray(speed, dtype=float))
        t_volt = self.kt * (self.v_bus - self.ke * w) / self.resistance
        return np.clip(np.minimum(self.peak_torque, t_volt), 0.0, None)

    def current_limits(self, speed: float) -> tuple[float, float]:
        """Achievable q-axis current range [A] at rotor speed ``speed`` [rad/s]."""
        emf = self.ke * speed
        i_hi = min(self.i_peak, (self.v_bus - emf) / self.resistance)
        i_lo = max(-self.i_peak, (-self.v_bus - emf) / self.resistance)
        if i_lo > i_hi:  # beyond no-load speed in both directions (should not happen)
            i_lo = i_hi = 0.0
        return i_lo, i_hi

    def copper_loss(self, current: ArrayLike) -> np.ndarray:
        i = np.asarray(current, dtype=float)
        return i**2 * self.resistance

    def thermal_step(self, temp: float, current: float, dt: float, t_amb: float = 25.0) -> float:
        """Advance winding temperature one step (exact solution for constant current)."""
        p = float(self.copper_loss(current))
        tau = self.r_th * self.c_th
        t_ss = t_amb + p * self.r_th
        return t_ss + (temp - t_ss) * np.exp(-dt / tau)


# Illustrative motors - round-number parameters representative of the classes of
# outrunner/frameless motors used in proprioceptive legged robots. They are NOT
# datasheet values for any particular commercial product.
MOTOR_LIBRARY: dict[str, BLDCMotor] = {
    "outrunner-60mm": BLDCMotor(
        name="outrunner-60mm",
        kt=0.055,
        resistance=0.30,
        inductance=80e-6,
        rotor_inertia=2.0e-5,
        v_bus=24.0,
        i_peak=30.0,
        i_cont=9.0,
        mass=0.22,
        r_th=3.0,
        c_th=40.0,
    ),
    "outrunner-90mm": BLDCMotor(
        name="outrunner-90mm",
        kt=0.090,
        resistance=0.17,
        inductance=60e-6,
        rotor_inertia=6.5e-5,
        v_bus=24.0,
        i_peak=45.0,
        i_cont=14.0,
        mass=0.45,
        r_th=2.2,
        c_th=80.0,
    ),
    "frameless-115mm": BLDCMotor(
        name="frameless-115mm",
        kt=0.140,
        resistance=0.12,
        inductance=50e-6,
        rotor_inertia=1.6e-4,
        v_bus=48.0,
        i_peak=50.0,
        i_cont=16.0,
        mass=0.80,
        r_th=1.6,
        c_th=150.0,
    ),
}
