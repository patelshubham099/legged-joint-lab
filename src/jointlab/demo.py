"""End-to-end pipeline: gait -> dynamics -> actuator sizing -> closed-loop simulation.

Used by the CLI, the examples, the Streamlit app and the static web dashboard.
"""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

from .actuators.actuator import JointActuator
from .robot.control import ComputedTorque, Controller, JointPID, TaskSpaceImpedance
from .robot.estimation import SensorSuite
from .robot.model import PlanarChain, two_link_leg
from .robot.simulation import GroundContact, SimLog, gait_reference, push_disturbance, simulate
from .robot.sizing import JointSelection, TaskProfile, size_leg_actuators
from .robot.trajectory import SteppingGait

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover
    import tomli as tomllib

CONTROLLERS = ("impedance", "computed-torque", "pid")


@dataclass
class DemoConfig:
    # gait / task
    body_mass_share: float = 2.5
    period: float = 0.5
    duty: float = 0.5
    step_length: float = 0.12
    step_height: float = 0.06
    ground_y: float = -0.33
    # actuator sizing
    sizing_margin: float = 1.5
    ratio_override: list[float] | None = None
    backlash_deg: float = 0.0
    transmission_stiffness: float = 4000.0
    # control
    controller: str = "impedance"
    stiffness: float = 1500.0  # task-space [N/m]
    damping: float = 40.0  # task-space [N s/m]
    kp: float = 900.0  # computed-torque [1/s^2] / PID [N m/rad]
    kd: float = 60.0
    ki: float = 20.0
    # simulation
    t_end: float = 3.0
    dt: float = 1e-3
    estimator: str = "kalman"
    push_force: list[float] = field(default_factory=lambda: [25.0, 0.0])
    push_time: float = 1.6
    push_width: float = 0.05
    encoder_counts: int = 4096
    gyro_noise: float = 0.02
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DemoConfig:
        flat: dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, dict):
                flat.update(v)
            else:
                flat[k] = v
        names = {f.name for f in fields(cls)}
        unknown = set(flat) - names
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**flat)

    @classmethod
    def from_toml(cls, path: str | Path) -> DemoConfig:
        with open(path, "rb") as fh:
            return cls.from_dict(tomllib.load(fh))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DemoResult:
    config: DemoConfig
    chain: PlanarChain
    gait: SteppingGait
    profile: TaskProfile
    selections: list[JointSelection]
    actuators: list[JointActuator]
    log: SimLog


def make_gait(cfg: DemoConfig) -> SteppingGait:
    return SteppingGait(
        period=cfg.period,
        duty=cfg.duty,
        step_length=cfg.step_length,
        step_height=cfg.step_height,
        ground_y=cfg.ground_y,
        body_mass_share=cfg.body_mass_share,
    )


def make_controller(
    name: str, chain: PlanarChain, actuators: list[JointActuator], cfg: DemoConfig
) -> Controller:
    arm = np.array([a.reflected_inertia for a in actuators])
    if name == "impedance":
        return TaskSpaceImpedance(
            chain, np.diag([cfg.stiffness] * 2), np.diag([cfg.damping] * 2), armature=arm
        )
    if name == "computed-torque":
        return ComputedTorque(
            chain, np.full(chain.n, cfg.kp), np.full(chain.n, cfg.kd), armature=arm
        )
    if name == "pid":
        # joint PID gains are torques per rad; scale the CT gains by a nominal inertia
        return JointPID(
            chain,
            np.full(chain.n, cfg.kp / 15.0),
            np.full(chain.n, cfg.kd / 40.0),
            np.full(chain.n, cfg.ki),
        )
    raise ValueError(f"controller must be one of {CONTROLLERS}")


def build_actuators(cfg: DemoConfig, chain: PlanarChain, gait: SteppingGait):
    profile, sels = size_leg_actuators(chain, gait, margin=cfg.sizing_margin)
    acts = []
    for j, s in enumerate(sels):
        a = s.actuator.with_(
            backlash=np.deg2rad(cfg.backlash_deg), stiffness=cfg.transmission_stiffness
        )
        if cfg.ratio_override:
            r = float(cfg.ratio_override[j])
            a = a.with_(ratio=r, label=f"{s.requirement.name}: {a.motor.name} x {r:g}:1")
        acts.append(a)
    return profile, sels, acts


def run_demo(cfg: DemoConfig | None = None, chain: PlanarChain | None = None) -> DemoResult:
    cfg = cfg or DemoConfig()
    chain = chain or two_link_leg()
    gait = make_gait(cfg)
    profile, sels, acts = build_actuators(cfg, chain, gait)
    ctrl = make_controller(cfg.controller, chain, acts, cfg)
    sensors = SensorSuite(
        encoder_counts=cfg.encoder_counts, gyro_noise=cfg.gyro_noise, seed=cfg.seed
    )
    ground = GroundContact(height=cfg.ground_y, belt_speed=-gait.stance_speed)
    dist = push_disturbance(cfg.push_force, cfg.push_time, cfg.push_width)
    log = simulate(
        chain,
        acts,
        ctrl,
        gait_reference(chain, gait),
        t_end=cfg.t_end,
        dt=cfg.dt,
        sensors=sensors,
        estimator=cfg.estimator,
        ground=ground,
        disturbance=dist,
    )
    return DemoResult(cfg, chain, gait, profile, sels, acts, log)
