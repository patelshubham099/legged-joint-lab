"""Actuator hardware models: motor, reducers, gear strength, joint dynamics, sweeps."""

from .actuator import (
    JointActuator,
    JointLoad,
    JointSimResult,
    impact_torque,
    make_actuator,
    simulate_joint,
    sine_reference,
    step_reference,
)
from .cycloidal import CycloidalDrive
from .gear_strength import MATERIALS, GearMaterial, min_face_width, rate_spur_pair
from .harmonic import HarmonicDrive
from .motor import MOTOR_LIBRARY, BLDCMotor
from .planetary import PlanetaryGearbox, PlanetaryStage, design_gearbox, find_stages
from .sweep import JointRequirement, SweepResult, pareto_mask, sweep_ratio

__all__ = [
    "BLDCMotor",
    "MOTOR_LIBRARY",
    "PlanetaryStage",
    "PlanetaryGearbox",
    "find_stages",
    "design_gearbox",
    "CycloidalDrive",
    "HarmonicDrive",
    "GearMaterial",
    "MATERIALS",
    "rate_spur_pair",
    "min_face_width",
    "JointActuator",
    "make_actuator",
    "JointLoad",
    "JointSimResult",
    "simulate_joint",
    "step_reference",
    "sine_reference",
    "impact_torque",
    "JointRequirement",
    "SweepResult",
    "sweep_ratio",
    "pareto_mask",
]
