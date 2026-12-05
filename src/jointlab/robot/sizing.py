"""Actuator sizing from robot dynamics - closes the loop from gear design to the robot.

1. Sample the task (e.g. a stepping gait) and compute joint ``q, qd, qdd`` by IK.
2. Inverse dynamics (RNEA) with the planned ground-reaction force gives the link-side
   torque demand ``tau(t)`` for every joint.
3. For every candidate motor, sweep the gear ratio. At each ratio the actuator must
   also accelerate its own reflected inertia: ``tau_out = tau + N^2 J_in qdd``. A ratio
   is feasible when every ``(tau_out, qd)`` point fits the output torque-speed envelope
   and the RMS torque fits the continuous rating (with margins).
4. Prefer quasi-direct drive: the lightest motor whose best feasible ratio fits a
   single planetary stage (<= 10:1); at that motor take the feasible ratio with the
   smallest reflected inertia. Then design a real planetary gearbox (tooth counts) for
   it and check sun/planet tooth strength at peak motor torque.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..actuators.actuator import JointActuator
from ..actuators.gear_strength import MATERIALS, min_face_width, rate_spur_pair
from ..actuators.motor import MOTOR_LIBRARY, BLDCMotor
from ..actuators.planetary import PlanetaryGearbox, design_gearbox
from ..actuators.sweep import JointRequirement, SweepResult, sweep_ratio
from .dynamics import rnea
from .model import PlanarChain
from .trajectory import SteppingGait, cartesian_to_joint


@dataclass
class TaskProfile:
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    tau: np.ndarray  # link-side torque demand (no actuator inertia)
    f_contact: np.ndarray


def gait_task_profile(
    chain: PlanarChain, gait: SteppingGait, cycles: int = 1, n_per_cycle: int = 400, elbow: int = 1
) -> TaskProfile:
    t = np.linspace(0.0, cycles * gait.period, cycles * n_per_cycle, endpoint=False)
    p, v, a, c, F = gait.sample(t)
    q, qd, qdd = cartesian_to_joint(chain, p, v, a, elbow)
    tau = np.array([rnea(chain, q[k], qd[k], qdd[k], f_tip=F[k]) for k in range(len(t))])
    return TaskProfile(t, q, qd, qdd, tau, F)


def joint_requirements(
    profile: TaskProfile, names: Sequence[str] | None = None
) -> list[JointRequirement]:
    reqs = []
    for j in range(profile.tau.shape[1]):
        tj, wj = profile.tau[:, j], profile.qd[:, j]
        reqs.append(
            JointRequirement(
                peak_torque=float(np.abs(tj).max()),
                peak_speed=float(np.abs(wj).max()),
                rms_torque=float(np.sqrt(np.mean(tj**2))),
                torque_points=tj,
                speed_points=wj,
                name=names[j] if names else f"joint{j + 1}",
            )
        )
    return reqs


@dataclass
class JointSelection:
    requirement: JointRequirement
    motor: BLDCMotor
    sweep: SweepResult
    target_ratio: float
    gearbox: PlanetaryGearbox
    face_width: float
    sun_rating: dict
    actuator: JointActuator

    def report(self) -> dict:
        g = self.gearbox
        st = g.stages[0]
        return {
            "joint": self.requirement.name,
            "peak_torque_req_Nm": round(self.requirement.peak_torque, 2),
            "rms_torque_req_Nm": round(self.requirement.rms_torque, 2),
            "peak_speed_req_rad_s": round(self.requirement.peak_speed, 2),
            "motor": self.motor.name,
            "target_ratio": round(self.target_ratio, 2),
            "gearbox": f"{len(g.stages)} stage(s) Zs/Zp/Zr={st.z_sun}/{st.z_planet}/{st.z_ring}"
            f" x{st.n_planets} planets, m={st.module * 1e3:.2f} mm",
            "actual_ratio": round(g.ratio, 3),
            "gearbox_efficiency": round(g.efficiency, 4),
            "backdrive_efficiency": round(g.backdrive_efficiency, 4),
            "reflected_inertia_kgm2": float(f"{self.actuator.reflected_inertia:.3e}"),
            "peak_output_torque_Nm": round(self.actuator.peak_torque, 2),
            "max_output_speed_rad_s": round(self.actuator.max_speed, 2),
            "face_width_mm": round(self.face_width * 1e3, 2),
            **{k: round(v, 2) for k, v in self.sun_rating.items()},
        }


def select_joint_actuator(
    req: JointRequirement,
    qdd_points: np.ndarray,
    motors: Sequence[BLDCMotor] | None = None,
    ratios: np.ndarray | None = None,
    link_inertia: float = 0.02,
    module: float = 0.8e-3,
    max_single_stage: float = 10.0,
) -> JointSelection:
    motors = list(motors or MOTOR_LIBRARY.values())
    motors.sort(key=lambda m: m.mass)
    ratios = np.linspace(3, 30, 55) if ratios is None else ratios
    options = []
    for m in motors:
        # include the actuator's own reflected inertia in the demand, ratio by ratio
        j_in = m.rotor_inertia * 1.15
        feas = []
        res = sweep_ratio(m, ratios, link_inertia, None)
        for r in ratios:
            tau_out = req.torque_points + r**2 * j_in * qdd_points
            rq = JointRequirement(
                float(np.abs(tau_out).max()),
                req.peak_speed,
                float(np.sqrt(np.mean(tau_out**2))),
                tau_out,
                req.speed_points,
                req.name,
            )
            single = sweep_ratio(m, np.array([r]), link_inertia, rq)
            feas.append(bool(single.feasible[0]))
        res.feasible = np.array(feas)
        if res.feasible.any():
            idx = np.flatnonzero(res.feasible)
            res.best_index = int(idx[np.argmin(res.reflected_inertia[idx])])
            options.append((m, res))
    if not options:
        raise ValueError(f"no motor/ratio meets the {req.name} requirement")
    # Quasi-direct-drive preference: lightest motor that works with a single-stage
    # reducer (<= max_single_stage); otherwise the lightest motor that works at all.
    single_stage = [o for o in options if o[1].ratio[o[1].best_index] <= max_single_stage]
    chosen = (single_stage or options)[0]
    m, res = chosen
    target = float(res.ratio[res.best_index])
    gb = design_gearbox(target, module=module, tol=0.08)
    st = gb.stages[0]
    # first (highest-speed) stage sun pinion carries the motor torque
    sun_torque = m.peak_torque
    ft_share = st.sun_tangential_force(sun_torque)
    torque_per_mesh = ft_share * st.z_sun * module / 2
    b = min_face_width(
        torque_per_mesh,
        st.z_sun,
        st.z_planet,
        module,
        s_f_min=1.4,
        s_h_min=1.0,
        material=MATERIALS["case-hardened-steel"],
    )
    b = max(b, 6 * module)  # practical minimum
    rating = rate_spur_pair(
        torque_per_mesh, st.z_sun, st.z_planet, module, b, material=MATERIALS["case-hardened-steel"]
    )
    act = JointActuator(
        motor=m,
        ratio=gb.ratio,
        efficiency=gb.efficiency,
        gear_input_inertia=0.15 * m.rotor_inertia,
        gearbox_mass=len(gb.stages) * 0.15,
        label=f"{req.name}: {m.name} x {gb.ratio:.2f}:1",
    )
    return JointSelection(
        req,
        m,
        res,
        target,
        gb,
        b,
        {"S_F_sun": rating.safety_bending, "S_H_sun": rating.safety_contact},
        act,
    )


def size_leg_actuators(
    chain: PlanarChain,
    gait: SteppingGait,
    motors: Sequence[BLDCMotor] | None = None,
    margin: float = 1.0,
) -> tuple[TaskProfile, list[JointSelection]]:
    prof = gait_task_profile(chain, gait)
    names = [lk.name or f"joint{i + 1}" for i, lk in enumerate(chain.links)]
    names = [{"thigh": "hip", "shank": "knee"}.get(nm, nm) for nm in names]
    reqs = joint_requirements(prof, names)
    sels = []
    for j, rq in enumerate(reqs):
        if margin != 1.0:
            rq.torque_points = rq.torque_points * margin
            rq.peak_torque *= margin
            rq.rms_torque *= margin
        sels.append(select_joint_actuator(rq, prof.qdd[:, j], motors))
    return prof, sels
