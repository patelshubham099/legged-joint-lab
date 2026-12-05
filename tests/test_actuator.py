import numpy as np
import pytest

from jointlab.actuators.actuator import (
    JointLoad,
    deadzone,
    impact_torque,
    make_actuator,
    simulate_joint,
    step_reference,
)
from jointlab.actuators.motor import MOTOR_LIBRARY
from jointlab.actuators.sweep import JointRequirement, pareto_mask, sweep_ratio


def test_actuator_metrics_scale_with_ratio():
    a5, a10 = make_actuator(ratio=5.0), make_actuator(ratio=10.0)
    assert a10.reflected_inertia == pytest.approx(4 * a5.reflected_inertia)
    assert a10.peak_torque == pytest.approx(2 * a5.peak_torque)
    assert a10.max_speed == pytest.approx(a5.max_speed / 2)


def test_deadzone():
    x = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    np.testing.assert_allclose(deadzone(x, 2.0), [-1, 0, 0, 0, 1])


def test_pid_step_settles_within_friction_band():
    act = make_actuator(ratio=9.0)
    r = simulate_joint(act, JointLoad(0.02, mgl=1.0), step_reference(0.5), t_end=1.0)
    assert abs(r.q[-1] - 0.5) < 3e-3  # ~0.17 deg: Coulomb friction stick band
    assert np.abs(r.current).max() <= act.motor.i_peak + 1e-9


def test_backlash_causes_limit_cycle_or_error_but_bounded():
    act = make_actuator(ratio=9.0, backlash=np.deg2rad(1.0))
    r = simulate_joint(act, reference=step_reference(0.3), t_end=0.8)
    assert np.all(np.isfinite(r.q))
    assert abs(r.q[-1] - 0.3) < np.deg2rad(1.5)


def test_impedance_renders_stiffness():
    act = make_actuator(ratio=6.0, coulomb_friction=0.0, viscous_friction=0.0)
    k = 30.0
    tau = 3.0
    r = simulate_joint(
        act, mode="impedance", kp=k, kd=1.0, t_end=1.5, external_torque=lambda t: tau
    )
    assert r.q[-1] == pytest.approx(tau / k, rel=0.03)  # static deflection = tau / K
    r2 = simulate_joint(
        act, mode="impedance", kp=k, kd=1.0, t_end=0.6, external_torque=impact_torque(15, 0.2, 0.01)
    )
    assert abs(r2.q[-1]) < 0.02  # returns to rest after impact


def test_sweep_feasibility_and_pareto():
    m = MOTOR_LIBRARY["outrunner-90mm"]
    req = JointRequirement(peak_torque=15.0, peak_speed=15.0, rms_torque=6.0)
    res = sweep_ratio(m, np.linspace(2, 30, 57), requirement=req)
    assert res.best_ratio is not None
    b = res.best_index
    assert res.peak_torque[b] >= 15.0
    # recommended = smallest-inertia feasible ratio
    assert res.reflected_inertia[b] == res.reflected_inertia[res.feasible].min()
    assert np.all((res.efficiency > 0.8) & (res.efficiency <= 1.0))
    assert res.pareto.any()


def test_pareto_mask_simple():
    pts = np.array([[1, 1], [2, 2], [0, 3], [3, 0]])
    np.testing.assert_array_equal(pareto_mask(pts), [True, False, True, True])
