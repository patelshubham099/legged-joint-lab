"""Gear-ratio design sweep with a joint requirement and Pareto front.

Run: python examples/02_ratio_sweep.py [output_dir]
"""

import sys
from pathlib import Path

import numpy as np

from jointlab.actuators import MOTOR_LIBRARY, JointRequirement, sweep_ratio
from jointlab.viz.plots import plot_sweep

out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
req = JointRequirement(peak_torque=18.0, peak_speed=12.0, rms_torque=7.0, name="knee")
res = sweep_ratio(MOTOR_LIBRARY["outrunner-90mm"], np.linspace(2, 40, 77), requirement=req)
b = res.best_index
print(
    f"feasible ratios: {res.ratio[res.feasible].min():.1f} .. {res.ratio[res.feasible].max():.1f}"
)
print(
    f"recommended N = {res.best_ratio:.1f}: J_r = {res.reflected_inertia[b]:.2e} kg m^2, "
    f"T_pk = {res.peak_torque[b]:.1f} N m, eta = {res.efficiency[b]:.3f}"
)
plot_sweep(res, out / "ratio_sweep.png", title="Knee actuator gear-ratio sweep (outrunner-90mm)")
print("saved", out / "ratio_sweep.png")
