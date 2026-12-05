import numpy as np
import pytest

from jointlab.robot.dynamics import (
    bias_forces,
    coriolis_matrix,
    forward_dynamics,
    gravity_vector,
    mass_matrix,
    rnea,
    total_energy,
)
from jointlab.robot.kinematics import jacobian_pos
from jointlab.robot.model import Link, PlanarChain


def test_rnea_matches_lagrangian_form(arm, rng):
    for _ in range(10):
        q, qd, qdd = rng.normal(size=(3, 3))
        tau = rnea(arm, q, qd, qdd)
        lagr = mass_matrix(arm, q) @ qdd + coriolis_matrix(arm, q, qd) @ qd + gravity_vector(arm, q)
        np.testing.assert_allclose(tau, lagr, atol=1e-8)


def test_two_link_closed_form(leg, rng):
    l1 = leg.links[0].length
    m1, m2 = leg.links[0].mass, leg.links[1].mass
    r1, r2 = leg.links[0].com, leg.links[1].com
    i1, i2 = leg.links[0].inertia, leg.links[1].inertia
    q = rng.normal(size=2)
    c2 = np.cos(q[1])
    M = np.array(
        [
            [
                i1 + m1 * r1**2 + i2 + m2 * (l1**2 + r2**2 + 2 * l1 * r2 * c2),
                i2 + m2 * (r2**2 + l1 * r2 * c2),
            ],
            [i2 + m2 * (r2**2 + l1 * r2 * c2), i2 + m2 * r2**2],
        ]
    )
    np.testing.assert_allclose(mass_matrix(leg, q), M, atol=1e-12)


def test_mass_matrix_spd(arm, rng):
    for _ in range(10):
        M = mass_matrix(arm, rng.normal(size=3))
        np.testing.assert_allclose(M, M.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(M) > 0)


def test_mdot_minus_2c_skew(arm, rng):
    q, qd = rng.normal(size=(2, 3))
    eps = 1e-6
    Mdot = (mass_matrix(arm, q + eps * qd) - mass_matrix(arm, q - eps * qd)) / (2 * eps)
    N = Mdot - 2 * coriolis_matrix(arm, q, qd)
    np.testing.assert_allclose(N, -N.T, atol=1e-6)


def test_pendulum_gravity():
    m, length = 2.0, 0.5
    chain = PlanarChain((Link(length, m, length, 0.0),))
    # horizontal point mass: tau = m g l
    assert gravity_vector(chain, np.array([0.0]))[0] == pytest.approx(m * 9.81 * length)
    assert gravity_vector(chain, np.array([-np.pi / 2]))[0] == pytest.approx(0.0, abs=1e-12)


def test_tip_force_static(leg, rng):
    q = rng.normal(size=2)
    F = np.array([5.0, -3.0])
    z = np.zeros(2)
    np.testing.assert_allclose(
        rnea(leg, q, z, z, f_tip=F), gravity_vector(leg, q) - jacobian_pos(leg, q).T @ F, atol=1e-12
    )


def test_energy_conservation_passive(arm):
    """Zero damping, zero torque: RK4 should conserve total energy."""
    q = np.array([0.4, -0.3, 0.6])
    qd = np.zeros(3)
    E0 = total_energy(arm, q, qd)
    h = 1e-3
    z = np.zeros(3)

    def f(q, qd):
        return qd, forward_dynamics(arm, q, qd, z)

    for _ in range(1000):  # 1 s of chaotic triple-pendulum motion
        k1 = f(q, qd)
        k2 = f(q + h / 2 * k1[0], qd + h / 2 * k1[1])
        k3 = f(q + h / 2 * k2[0], qd + h / 2 * k2[1])
        k4 = f(q + h * k3[0], qd + h * k3[1])
        q = q + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        qd = qd + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    assert abs(total_energy(arm, q, qd) - E0) < 1e-4 * max(1.0, abs(E0))
    assert np.abs(qd).max() > 1.0  # it actually moved


def test_bias_is_rnea_without_acceleration(leg, rng):
    q, qd = rng.normal(size=(2, 2))
    np.testing.assert_allclose(
        bias_forces(leg, q, qd),
        coriolis_matrix(leg, q, qd) @ qd + gravity_vector(leg, q),
        atol=1e-8,
    )
