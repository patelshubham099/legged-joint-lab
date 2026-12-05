"""Harmonic (strain-wave) drive: ratio and piecewise-linear torsional stiffness.

Wave generator = input, circular spline fixed, flexspline = output:
``i = Z_fs / (Z_cs - Z_fs)`` (output reversed), with ``Z_cs - Z_fs = 2`` typically.

Torsional compliance follows the three-segment linear model used in strain-wave gear
catalogues: stiffness ``K1`` up to ``T1``, ``K2`` up to ``T2`` and ``K3`` beyond.
Hysteresis and lost motion are ignored.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class HarmonicDrive:
    z_flexspline: int = 100
    z_circular: int = 102
    k1: float = 1.3e4  # [N m/rad]
    k2: float = 1.7e4
    k3: float = 2.5e4
    t1: float = 7.0  # [N m]
    t2: float = 25.0
    efficiency_rated: float = 0.75

    @property
    def ratio(self) -> float:
        return self.z_flexspline / (self.z_circular - self.z_flexspline)

    def windup(self, torque: ArrayLike) -> np.ndarray:
        """Torsional wind-up angle [rad] for an output torque [N m]."""
        t = np.abs(np.asarray(torque, dtype=float))
        a1 = self.t1 / self.k1
        a2 = a1 + (self.t2 - self.t1) / self.k2
        th = np.where(
            t <= self.t1,
            t / self.k1,
            np.where(t <= self.t2, a1 + (t - self.t1) / self.k2, a2 + (t - self.t2) / self.k3),
        )
        return np.sign(np.asarray(torque, dtype=float)) * th

    def secant_stiffness(self, torque: float) -> float:
        return float(abs(torque) / abs(self.windup(torque))) if torque else self.k1
