"""Gear-ratio design-space sweep for a geared joint actuator.

For a motor and a range of reduction ratios ``N`` we evaluate (output side):

- reflected inertia        ``J_r = N^2 (J_rotor + J_gear)``
- peak torque              ``T_pk = eta(N) N Kt I_peak``
- continuous torque        ``T_c = eta(N) N Kt I_cont``
- no-load speed            ``w_0 = V / (Ke N)``
- efficiency               product of planetary-stage efficiencies (stages of <= 10:1)
- mass proxy               motor mass + per-stage housing/gear mass growing with torque
- acceleration capability  ``T_pk / (J_r + J_link)``  (a bandwidth proxy)
- back-drive torque        output-referred breakaway friction
- transparency index       ``J_link / (J_r + J_link)`` (1 = perfectly transparent)

A joint requirement (from the robot dynamics) marks feasible ratios: every required
(torque, speed) operating point must lie under the output torque-speed envelope and
the RMS torque under the continuous rating. Among feasible ratios the recommended one
minimises reflected inertia (best impact tolerance / transparency, cf. Wensing et al.,
2017), i.e. the smallest feasible ratio. The Pareto set trades reflected inertia, mass,
efficiency and torque density.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .motor import BLDCMotor
from .planetary import stage_efficiency_estimate


@dataclass
class JointRequirement:
    """Joint-level demand, usually produced by :mod:`jointlab.robot.sizing`."""

    peak_torque: float
    peak_speed: float
    rms_torque: float = 0.0
    torque_points: np.ndarray = field(default_factory=lambda: np.zeros(0))
    speed_points: np.ndarray = field(default_factory=lambda: np.zeros(0))
    name: str = "joint"


@dataclass
class SweepResult:
    ratio: np.ndarray
    stages: np.ndarray
    efficiency: np.ndarray
    reflected_inertia: np.ndarray
    peak_torque: np.ndarray
    cont_torque: np.ndarray
    max_speed: np.ndarray
    mass: np.ndarray
    accel_capability: np.ndarray
    backdrive_torque: np.ndarray
    transparency: np.ndarray
    torque_density: np.ndarray
    feasible: np.ndarray
    pareto: np.ndarray
    best_index: int | None
    motor: str = ""

    @property
    def best_ratio(self) -> float | None:
        return None if self.best_index is None else float(self.ratio[self.best_index])

    def as_rows(self) -> list[dict]:
        keys = [
            "ratio",
            "stages",
            "efficiency",
            "reflected_inertia",
            "peak_torque",
            "cont_torque",
            "max_speed",
            "mass",
            "accel_capability",
            "backdrive_torque",
            "transparency",
            "torque_density",
            "feasible",
            "pareto",
        ]
        return [{k: getattr(self, k)[i].item() for k in keys} for i in range(len(self.ratio))]


def stage_count(ratio: float, max_stage_ratio: float = 10.0) -> int:
    if ratio <= 1.0:
        return 0
    return max(1, math.ceil(math.log(ratio) / math.log(max_stage_ratio) - 1e-9))


def gearbox_efficiency(ratio: float, max_stage_ratio: float = 10.0) -> float:
    """Smooth planetary-gearbox efficiency estimate: equal stages of <= ``max_stage_ratio``.

    Real tooth counts are chosen later (:func:`jointlab.actuators.planetary.design_gearbox`).
    """
    n = stage_count(ratio, max_stage_ratio)
    if n == 0:
        return 1.0
    return stage_efficiency_estimate(ratio ** (1.0 / n)) ** n


def pareto_mask(objectives: np.ndarray) -> np.ndarray:
    """Non-dominated rows for a (n_points, n_obj) array of objectives to *minimise*."""
    n = objectives.shape[0]
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        dominated = np.all(objectives <= objectives[i], axis=1) & np.any(
            objectives < objectives[i], axis=1
        )
        if dominated.any():
            mask[i] = False
    return mask


def sweep_ratio(
    motor: BLDCMotor,
    ratios: np.ndarray | None = None,
    link_inertia: float = 0.02,
    requirement: JointRequirement | None = None,
    max_stage_ratio: float = 10.0,
    gear_inertia_frac: float = 0.15,
    motor_coulomb: float = 0.008,
    stage_coulomb: float = 0.04,
    speed_margin: float = 1.1,
    torque_margin: float = 1.1,
) -> SweepResult:
    ratios = np.asarray(ratios if ratios is not None else np.linspace(2, 40, 77), dtype=float)
    st = np.array([stage_count(r, max_stage_ratio) for r in ratios])
    eta = np.array([gearbox_efficiency(r, max_stage_ratio) for r in ratios])
    j_in = motor.rotor_inertia * (1 + gear_inertia_frac)
    jr = ratios**2 * j_in
    tpk = eta * ratios * motor.peak_torque
    tc = eta * ratios * motor.cont_torque
    w0 = motor.no_load_speed / ratios
    gb_mass = st * (0.06 + 0.004 * tpk)
    mass = motor.mass + gb_mass
    acc = tpk / (jr + link_inertia)
    backdrive = ratios * motor_coulomb + st * stage_coulomb
    transp = link_inertia / (jr + link_inertia)
    tdens = tpk / mass

    feasible = np.ones_like(ratios, dtype=bool)
    if requirement is not None:
        for k, r in enumerate(ratios):
            tp = requirement.torque_points
            wp = requirement.speed_points
            if tp.size == 0:
                tp = np.array([requirement.peak_torque])
                wp = np.array([requirement.peak_speed])
            env = eta[k] * r * motor.max_torque(np.abs(wp) * r * speed_margin)
            ok_pts = np.all(np.abs(tp) * torque_margin <= env)
            ok_rms = requirement.rms_torque * torque_margin <= tc[k]
            ok_speed = requirement.peak_speed * speed_margin <= w0[k]
            feasible[k] = bool(ok_pts and ok_rms and ok_speed)

    obj = np.column_stack([jr, mass, -eta, -tdens])
    pareto = pareto_mask(obj)
    best = None
    if feasible.any():
        idx = np.flatnonzero(feasible)
        best = int(idx[np.argmin(jr[idx] + 0.02 * mass[idx])])
    return SweepResult(
        ratios,
        st,
        eta,
        jr,
        tpk,
        tc,
        w0,
        mass,
        acc,
        backdrive,
        transp,
        tdens,
        feasible,
        pareto,
        best,
        motor.name,
    )
