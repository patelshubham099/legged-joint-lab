import numpy as np
import pytest

from jointlab.robot.kinematics import (
    condition_number,
    fk,
    force_ellipse_axes,
    ik_analytic,
    ik_numeric,
    is_singular,
    jacobian,
    jacobian_dot,
    joint_positions,
    manipulability,
)


def test_fk_known_pose(leg):
    p = fk(leg, np.array([-np.pi / 2, 0.0]))
    np.testing.assert_allclose(p[:2], [0.0, -0.44], atol=1e-12)
    pts = joint_positions(leg, np.array([0.0, np.pi / 2]))
    np.testing.assert_allclose(pts[-1], [0.22, 0.22], atol=1e-12)


@pytest.mark.parametrize("elbow", [1, -1])
def test_ik_fk_roundtrip_2link(leg, rng, elbow):
    for _ in range(50):
        q = np.array([rng.uniform(-np.pi, np.pi), elbow * rng.uniform(0.2, 2.8)])
        x = fk(leg, q)[:2]
        q2 = ik_analytic(leg, x, elbow)
        np.testing.assert_allclose(fk(leg, q2)[:2], x, atol=1e-10)
        np.testing.assert_allclose(np.angle(np.exp(1j * (q2 - q))), 0, atol=1e-8)


def test_ik_3link_with_orientation(arm, rng):
    for _ in range(30):
        q = rng.uniform(-1.5, 1.5, 3)
        q[1] = abs(q[1]) + 0.2
        pose = fk(arm, q)
        q2 = ik_analytic(arm, pose, elbow=1)
        np.testing.assert_allclose(fk(arm, q2), pose, atol=1e-10)


def test_numeric_ik_matches(leg, arm, rng):
    q_true = np.array([-1.8, 1.2])
    x = fk(leg, q_true)[:2]
    q, ok, _ = ik_numeric(leg, x, q0=np.array([-1.5, 0.8]))
    assert ok
    np.testing.assert_allclose(fk(leg, q)[:2], x, atol=1e-8)
    pose = fk(arm, np.array([0.3, 0.9, -0.4]))
    q, ok, _ = ik_numeric(arm, pose, q0=np.array([0.2, 0.5, 0.0]))
    assert ok
    np.testing.assert_allclose(fk(arm, q), pose, atol=1e-8)


def test_unreachable_raises(leg):
    with pytest.raises(ValueError):
        ik_analytic(leg, np.array([1.0, 0.0]))


def test_jacobian_vs_finite_difference(arm, rng):
    for _ in range(10):
        q = rng.normal(size=3)
        J = jacobian(arm, q)
        eps = 1e-6
        Jn = np.column_stack(
            [(fk(arm, q + eps * e) - fk(arm, q - eps * e)) / (2 * eps) for e in np.eye(3)]
        )
        np.testing.assert_allclose(J, Jn, atol=1e-8)


def test_jacobian_dot_vs_finite_difference(arm, rng):
    q, qd = rng.normal(size=3), rng.normal(size=3)
    eps = 1e-6
    Jd_num = (jacobian(arm, q + eps * qd) - jacobian(arm, q - eps * qd)) / (2 * eps)
    np.testing.assert_allclose(jacobian_dot(arm, q, qd), Jd_num, atol=1e-7)


def test_singularity(leg):
    assert is_singular(leg, np.array([-1.0, 0.0]))  # straight knee
    assert is_singular(leg, np.array([-1.0, np.pi]))  # folded
    assert not is_singular(leg, np.array([-1.0, 1.0]))
    # manipulability for 2-link = l1 l2 |sin q2|
    assert manipulability(leg, np.array([0.3, 1.1])) == pytest.approx(0.22 * 0.22 * np.sin(1.1))
    assert condition_number(leg, np.array([-1.0, 1e-9])) > 1e6


def test_force_capability(leg):
    q = np.array([-2.0, 1.4])
    F = force_ellipse_axes(leg, q, np.array([10.0, 20.0]))
    assert np.all(F > 0)
