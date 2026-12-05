from dataclasses import replace

import numpy as np
import pytest

from jointlab.actuators import (
    MOTOR_LIBRARY,
    CycloidalDrive,
    make_actuator,
    simulate_joint,
    step_reference,
    sweep_ratio,
)
from jointlab.demo import DemoConfig, run_demo
from jointlab.viz import plots
from jointlab.viz.animate import animate_log


@pytest.fixture(scope="module")
def demo():
    return run_demo(replace(DemoConfig(), t_end=0.4, push_time=0.2))


def test_all_static_plots(tmp_path, demo, leg):
    res = sweep_ratio(MOTOR_LIBRARY["outrunner-90mm"], np.linspace(2, 20, 10))
    plots.plot_sweep(res, tmp_path / "s.png")
    plots.plot_cycloid(CycloidalDrive(), tmp_path / "c.png")
    jr = simulate_joint(make_actuator(), reference=step_reference(0.2), t_end=0.1)
    plots.plot_joint_responses([("a", jr), ("b", jr)], tmp_path / "j.png")
    plots.plot_tracking(demo.log, tmp_path / "t.png")
    plots.plot_estimation(demo.log, demo.config.dt, tmp_path / "e.png")
    plots.plot_workspace(leg, tmp_path / "w.png")
    plots.plot_requirements(demo.profile, demo.selections, tmp_path / "r.png")
    for name in "scjtewr":
        assert (tmp_path / f"{name}.png").stat().st_size > 5000


def test_gif(tmp_path, demo):
    p = animate_log(demo.chain, demo.log, tmp_path / "leg.gif", fps=10, t_max=0.3, ground_y=-0.33)
    assert p.read_bytes()[:3] == b"GIF"
