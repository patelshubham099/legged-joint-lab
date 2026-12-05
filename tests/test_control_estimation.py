import numpy as np
import pytest

from jointlab.actuators.actuator import make_actuator
from jointlab.robot.control import (
    ComputedTorque,
    JointPID,
    Reference,
    TaskSpaceImpedance,
    critically_damped,
)
from jointlab.robot.dynamics import forward_dynamics, gravity_vector
from jointlab.robot.estimation import JointStateEstimator, KalmanFilter, SensorSuite
from jointlab.robot.kinematics import fk, ik_analytic
from jointlab.robot.simulation import simulate


def _hold_ref(chain, x):
    q = ik_analytic(chain, np.asarray(x))
    z = np.zeros(chain.n)
    return lambda t: Reference(q, z, z, np.asarray(x, float), np.zeros(2), np.zeros(2))


def test_critically_damped():
    kp, kd = critically_damped(10.0, 2.0)
    assert kp == 200.0 and kd == 40.0


def test_computed_torque_on_ideal_plant(leg):
    """Exact model + rigid joints -> error dynamics e'' + kd e' + kp e = 0."""
    ctrl = ComputedTorque(leg, np.array([400.0, 400.0]), np.array([40.0, 40.0]))
    q = np.array([-1.2, 1.0])
    qd = np.zeros(2)
    qt = np.array([-1.7, 1.4])
    ref = Reference(qt, np.zeros(2), np.zeros(2))
    h = 1e-3
    for _ in range(1500):
        tau = ctrl.compute(q, qd, ref, h)
        qdd = forward_dynamics(leg, q, qd, tau)
        qd = qd + h * qdd
        q = q + h * qd
    np.testing.assert_allclose(q, qt, atol=1e-4)


def test_gravity_compensation_holds_pose(leg):
    ctrl = JointPID(leg, [0.0, 0.0], [0.0, 0.0])
    q = np.array([-1.0, 0.7])
    tau = ctrl.compute(q, np.zeros(2), Reference(q, np.zeros(2), np.zeros(2)), 1e-3)
    np.testing.assert_allclose(tau, gravity_vector(leg, q))


@pytest.mark.parametrize("which", ["impedance", "ct", "pid"])
def test_controllers_converge_with_actuators(leg, which):
    acts = [make_actuator("outrunner-60mm", 6.0), make_actuator("outrunner-90mm", 8.0)]
    arm = np.array([a.reflected_inertia for a in acts])
    ctrl = {
        "impedance": TaskSpaceImpedance(
            leg, np.diag([2000.0, 2000.0]), np.diag([60.0, 60.0]), armature=arm
        ),
        "ct": ComputedTorque(leg, np.array([900.0, 900.0]), np.array([60.0, 60.0]), armature=arm),
        "pid": JointPID(leg, [60.0, 60.0], [1.5, 1.5], [40.0, 40.0]),
    }[which]
    target = np.array([0.05, -0.30])
    log = simulate(
        leg,
        acts,
        ctrl,
        _hold_ref(leg, target),
        t_end=1.0,
        estimator="perfect",
        q0=ik_analytic(leg, np.array([-0.05, -0.35])),
    )
    err = np.linalg.norm(fk(leg, log.q[-1])[:2] - target)
    tol = 0.006 if which == "impedance" else 0.003  # impedance has gravity-model-free sag
    assert err < tol, err


def test_impedance_stiffness_static_deflection(leg):
    """A constant tip force F deflects an impedance-controlled tip by ~F/K."""
    acts = [
        make_actuator("outrunner-90mm", 6.0, coulomb_friction=0.0, viscous_friction=0.0),
        make_actuator("outrunner-90mm", 6.0, coulomb_friction=0.0, viscous_friction=0.0),
    ]
    K = 1000.0
    ctrl = TaskSpaceImpedance(leg, np.diag([K, K]), np.diag([50.0, 50.0]), inertia_ff=False)
    target = np.array([0.0, -0.30])
    F = np.array([10.0, 0.0])
    log = simulate(
        leg,
        acts,
        ctrl,
        _hold_ref(leg, target),
        t_end=1.0,
        estimator="perfect",
        disturbance=lambda t: F,
    )
    dx = fk(leg, log.q[-1])[:2] - target
    assert dx[0] == pytest.approx(F[0] / K, rel=0.08)


def test_kalman_filter_constant_velocity():
    dt = 0.01
    F = np.array([[1, dt], [0, 1]])
    H = np.array([[1.0, 0.0]])
    kf = KalmanFilter(F, H, 1e-6 * np.eye(2), np.array([[1e-4]]), np.zeros(2), np.eye(2))
    rng = np.random.default_rng(0)
    for k in range(500):
        kf.predict()
        kf.update(np.array([2.0 * k * dt + rng.normal(0, 0.01)]))
    assert kf.x[1] == pytest.approx(2.0, abs=0.05)
    assert np.all(np.linalg.eigvalsh(kf.P) > 0)


def test_joint_estimator_beats_finite_difference():
    dt = 1e-3
    sensors = SensorSuite(encoder_counts=2048, encoder_noise=3e-4, gyro_noise=0.05, seed=1)
    est = JointStateEstimator(2, dt, sensors)
    t = np.arange(0, 2, dt)
    q_true = np.column_stack([0.5 * np.sin(2 * np.pi * t), 0.3 * np.sin(4 * np.pi * t)])
    qd_true = np.column_stack([np.pi * np.cos(2 * np.pi * t), 1.2 * np.pi * np.cos(4 * np.pi * t)])
    kf_err, fd_err, prev = [], [], None
    for k in range(len(t)):
        qm = sensors.read_encoders(q_true[k])
        qdm = sensors.read_joint_rates(qd_true[k])
        _, qdh = est.step(qm, qdm)
        if k > 200:
            kf_err.append(qdh - qd_true[k])
            fd_err.append((qm - prev) / dt - qd_true[k])
        prev = qm
    kf_rms = np.sqrt(np.mean(np.square(kf_err)))
    fd_rms = np.sqrt(np.mean(np.square(fd_err)))
    assert kf_rms < 0.2 * fd_rms
