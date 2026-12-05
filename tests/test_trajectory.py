import numpy as np
import pytest

from jointlab.robot.kinematics import fk
from jointlab.robot.trajectory import (
    SteppingGait,
    cartesian_line,
    cartesian_to_joint,
    cubic,
    minimum_jerk,
    quintic,
    via_point_spline,
)


def test_cubic_boundary_conditions():
    tr = cubic([0.0, 1.0], [1.0, -1.0], 2.0, v0=[0.5, 0.0], v1=[0.0, 0.2])
    p, v, _ = tr(0.0)
    np.testing.assert_allclose(p, [0, 1])
    np.testing.assert_allclose(v, [0.5, 0])
    p, v, _ = tr(2.0)
    np.testing.assert_allclose(p, [1, -1], atol=1e-12)
    np.testing.assert_allclose(v, [0, 0.2], atol=1e-12)


def test_quintic_boundary_conditions():
    tr = quintic(0.0, 2.0, 1.5, v0=0.3, v1=-0.1, a0=1.0, a1=0.5)
    p0, v0, a0 = tr(0.0)
    p1, v1, a1 = tr(1.5)
    np.testing.assert_allclose([p0[0], v0[0], a0[0]], [0, 0.3, 1.0], atol=1e-12)
    np.testing.assert_allclose([p1[0], v1[0], a1[0]], [2.0, -0.1, 0.5], atol=1e-10)


def test_minimum_jerk_known_peak_velocity():
    # rest-to-rest min-jerk: peak velocity = 1.875 * D / T at t = T/2
    tr = minimum_jerk(0.0, 1.0, 2.0)
    _, v, a = tr(1.0)
    assert v[0] == pytest.approx(1.875 / 2.0)
    assert a[0] == pytest.approx(0.0, abs=1e-12)


def test_derivatives_consistent():
    tr = quintic(0.0, 1.0, 1.0, v0=0.2)
    t = np.linspace(0, 1, 2001)
    p, v, a = tr(t)
    np.testing.assert_allclose(np.gradient(p[:, 0], t)[5:-5], v[5:-5, 0], atol=1e-5)
    np.testing.assert_allclose(np.gradient(v[:, 0], t)[5:-5], a[5:-5, 0], atol=1e-4)


def test_spline_and_line():
    f = via_point_spline(np.array([0, 1, 2.0]), np.array([[0, 0], [1, 2], [0, 1.0]]))
    p, v, _ = f(1.0)
    np.testing.assert_allclose(p, [1, 2])
    np.testing.assert_allclose(f(0.0)[1], [0, 0], atol=1e-12)
    line = cartesian_line([0, 0], [0.1, 0.2], 1.0)
    p, _, _ = line(np.linspace(0, 1, 11))
    # stays on the straight line
    np.testing.assert_allclose(p[:, 1], 2 * p[:, 0], atol=1e-12)


def test_gait_continuity_and_grf():
    g = SteppingGait()
    t = np.linspace(0, 2 * g.period, 4001)
    p, v, a, c, F = g.sample(t)
    assert np.max(np.abs(np.diff(p, axis=0))) < 1e-3  # continuous position
    assert np.max(np.abs(np.diff(v, axis=0))) < 0.05  # continuous velocity
    assert np.all(p[c, 1] == pytest.approx(g.ground_y))
    # cycle-averaged GRF supports the carried mass
    assert F[:-1, 1].mean() == pytest.approx(g.body_mass_share * g.gravity, rel=0.01)


def test_cartesian_to_joint(leg):
    g = SteppingGait()
    t = np.linspace(0, g.period, 200, endpoint=False)
    p, v, a, _, _ = g.sample(t)
    q, qd, qdd = cartesian_to_joint(leg, p, v, a)
    xs = np.array([fk(leg, qi)[:2] for qi in q])
    np.testing.assert_allclose(xs, p, atol=1e-10)
    np.testing.assert_allclose(np.gradient(q[:, 0], t)[3:-3], qd[3:-3, 0], atol=0.05)
