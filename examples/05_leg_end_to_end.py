"""End-to-end: gait -> inverse dynamics -> actuator sizing -> closed-loop control with a
Kalman filter, compared across three controllers, plus a GIF of the leg.

Run: python examples/05_leg_end_to_end.py [output_dir]
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt

from jointlab.demo import CONTROLLERS, DemoConfig, run_demo
from jointlab.viz.animate import animate_log
from jointlab.viz.plots import plot_estimation, plot_requirements, plot_tracking

out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
cfg = DemoConfig()
results = {c: run_demo(replace(cfg, controller=c)) for c in CONTROLLERS}
main = results["impedance"]

print("Actuator sizing from the gait dynamics:")
for s in main.selections:
    print(json.dumps(s.report(), indent=2))
print("\nClosed-loop results (t > 0.5 s, push included):")
for c, r in results.items():
    s = r.log.summary(0.5)
    print(
        f"  {c:16s} RMS tip error {s['rms_tip_error_mm']:6.2f} mm, max "
        f"{s['max_tip_error_mm']:6.2f} mm, peak torque {s['peak_joint_torque_Nm']}"
    )

plot_requirements(main.profile, main.selections, out / "actuator_sizing.png")
plot_tracking(
    main.log,
    out / "leg_tracking.png",
    title="Task-space impedance control: stepping on a treadmill, 25 N push at 1.6 s",
)
plot_estimation(main.log, cfg.dt, out / "state_estimation.png")

fig, ax = plt.subplots(figsize=(9, 3.2))
for c, r in results.items():
    ax.plot(r.log.t, r.log.tracking_error * 1e3, label=c, lw=1)
ax.axvspan(cfg.push_time, cfg.push_time + cfg.push_width, color="red", alpha=0.15, label="push")
ax.set_xlabel("t [s]")
ax.set_ylabel("tip error [mm]")
ax.set_title("Controller comparison - same actuators, sensors and disturbance")
ax.legend()
fig.tight_layout()
fig.savefig(out / "controller_comparison.png")

animate_log(main.chain, main.log, out / "leg_demo.gif", fps=20, t_max=2.2, ground_y=cfg.ground_y)
print(f"\nsaved figures and leg_demo.gif to {out}/")
