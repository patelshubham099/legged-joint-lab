"""Single geared actuator (scipy ODE): PID step, backlash (collocated vs non-collocated
damping), sine tracking and an impact in impedance mode.

Run: python examples/04_single_actuator.py [output_dir]
"""

import sys
from pathlib import Path

import numpy as np

from jointlab.actuators import (
    JointLoad,
    impact_torque,
    make_actuator,
    simulate_joint,
    sine_reference,
    step_reference,
)
from jointlab.viz.plots import plot_joint_responses

out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
act = make_actuator("outrunner-90mm", 9.0)
act_bl = act.with_(backlash=np.deg2rad(1.0))
load = JointLoad(inertia=0.02, mgl=1.5)
runs = [
    ("PID step, rigid-ish gear", simulate_joint(act, load, step_reference(0.5), t_end=0.6)),
    ("PID step, 1 deg backlash", simulate_joint(act_bl, load, step_reference(0.5), t_end=0.6)),
    (
        "same, link-velocity D (rattles)",
        simulate_joint(act_bl, load, step_reference(0.5), t_end=0.6, velocity_feedback="output"),
    ),
    ("PID 3 Hz sine", simulate_joint(act, load, sine_reference(0.3, 3.0), t_end=0.8)),
    (
        "impedance K=40, 15 N m impact",
        simulate_joint(
            act,
            load,
            mode="impedance",
            kp=40,
            kd=1.0,
            external_torque=impact_torque(15.0, 0.2, 0.01),
            t_end=0.6,
        ),
    ),
]
for name, r in runs:
    print(
        f"{name:34s} final error {abs(r.q[-1] - r.q_ref[-1]) * 1e3:7.2f} mrad, "
        f"peak current {np.abs(r.current).max():5.1f} A"
    )
print(
    f"{act.label}: J_r = {act.reflected_inertia:.2e} kg m^2, transmission resonance "
    f"{act.transmission_natural_frequency / (2 * np.pi):.0f} Hz"
)
plot_joint_responses(runs, out / "single_actuator.png")
print("saved", out / "single_actuator.png")
