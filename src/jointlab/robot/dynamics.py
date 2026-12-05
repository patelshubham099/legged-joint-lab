"""Rigid-body dynamics of planar serial chains.

``M(q) q_dd + C(q, q_d) q_d + g(q) = tau + J^T F_tip``

- :func:`rnea` - recursive Newton-Euler inverse dynamics (Featherstone-style, planar).
- :func:`mass_matrix` - ``M = sum_i m_i Jv_i^T Jv_i + I_i Jw_i^T Jw_i``.
- :func:`coriolis_matrix` - Christoffel symbols of the first kind, so that
  ``M_dot - 2 C`` is skew-symmetric (property used in passivity-based control).
"""

from __future__ import annotations

import numpy as np

from .kinematics import jacobian_pos, link_angles
from .model import PlanarChain


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def rnea(
    chain: PlanarChain,
    q: np.ndarray,
    qd: np.ndarray,
    qdd: np.ndarray,
    f_tip: np.ndarray | None = None,
    gravity: bool = True,
) -> np.ndarray:
    """Joint torques for the given motion. ``f_tip`` = force the *environment* applies
    to the tip (world frame); it is resisted by the joints."""
    n = chain.n
    th = link_angles(np.asarray(q, dtype=float))
    w = np.cumsum(qd)
    al = np.cumsum(qdd)
    g = chain.gravity if gravity else 0.0
    a_joint = np.array([0.0, g])  # base accelerates upward == gravity downward
    a_com = np.zeros((n, 2))
    e = np.column_stack([np.cos(th), np.sin(th)])
    nrm = np.column_stack([-np.sin(th), np.cos(th)])
    for i, lk in enumerate(chain.links):
        a_com[i] = a_joint + al[i] * lk.com * nrm[i] - w[i] ** 2 * lk.com * e[i]
        a_joint = a_joint + al[i] * lk.length * nrm[i] - w[i] ** 2 * lk.length * e[i]

    tau = np.zeros(n)
    f_next = -np.asarray(f_tip, dtype=float) if f_tip is not None else np.zeros(2)
    n_next = 0.0
    for i in range(n - 1, -1, -1):
        lk = chain.links[i]
        f_i = lk.mass * a_com[i] + f_next
        # Euler about the COM, solved for the moment at joint i
        r_ic = lk.com * e[i]  # joint i -> COM
        r_cn = (lk.length - lk.com) * e[i]  # COM -> joint i+1
        n_i = n_next + lk.inertia * al[i] + _cross(r_ic, f_i) + _cross(r_cn, f_next)
        tau[i] = n_i
        f_next, n_next = f_i, n_i
    return tau


def com_positions(chain: PlanarChain, q: np.ndarray) -> np.ndarray:
    th = link_angles(np.asarray(q, dtype=float))
    out = np.zeros((chain.n, 2))
    p = np.asarray(chain.base, dtype=float).copy()
    for i, lk in enumerate(chain.links):
        e = np.array([np.cos(th[i]), np.sin(th[i])])
        out[i] = p + lk.com * e
        p = p + lk.length * e
    return out


def com_jacobian(chain: PlanarChain, q: np.ndarray, i: int) -> np.ndarray:
    """Linear-velocity Jacobian ``(2, n)`` of the COM of link ``i``."""
    th = link_angles(np.asarray(q, dtype=float))
    J = np.zeros((2, chain.n))
    for j in range(i + 1):
        # contribution of joint j: rotate everything distal to it (up to COM i)
        s = 0.0
        c = 0.0
        for k in range(j, i + 1):
            d = chain.links[k].com if k == i else chain.links[k].length
            s += d * np.sin(th[k])
            c += d * np.cos(th[k])
        J[:, j] = [-s, c]
    return J


def mass_matrix(chain: PlanarChain, q: np.ndarray) -> np.ndarray:
    n = chain.n
    M = np.zeros((n, n))
    for i, lk in enumerate(chain.links):
        Jv = com_jacobian(chain, q, i)
        Jw = np.zeros(n)
        Jw[: i + 1] = 1.0
        M += lk.mass * Jv.T @ Jv + lk.inertia * np.outer(Jw, Jw)
    return M


def gravity_vector(chain: PlanarChain, q: np.ndarray) -> np.ndarray:
    z = np.zeros(chain.n)
    return rnea(chain, q, z, z)


def bias_forces(chain: PlanarChain, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """``h = C(q, qd) qd + g(q)``."""
    return rnea(chain, q, qd, np.zeros(chain.n))


def coriolis_matrix(
    chain: PlanarChain, q: np.ndarray, qd: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    n = chain.n
    dM = np.zeros((n, n, n))  # dM[k] = dM/dq_k
    for k in range(n):
        dq = np.zeros(n)
        dq[k] = eps
        dM[k] = (mass_matrix(chain, q + dq) - mass_matrix(chain, q - dq)) / (2 * eps)
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C[i, j] = 0.5 * sum((dM[k][i, j] + dM[j][i, k] - dM[i][j, k]) * qd[k] for k in range(n))
    return C


def forward_dynamics(
    chain: PlanarChain,
    q: np.ndarray,
    qd: np.ndarray,
    tau: np.ndarray,
    f_tip: np.ndarray | None = None,
    extra_inertia: np.ndarray | None = None,
) -> np.ndarray:
    """Joint accelerations. ``extra_inertia`` adds e.g. reflected rotor inertia to diag(M)."""
    M = mass_matrix(chain, q)
    if extra_inertia is not None:
        M = M + np.diag(extra_inertia)
    rhs = np.asarray(tau, dtype=float) - bias_forces(chain, q, qd)
    if f_tip is not None:
        rhs = rhs + jacobian_pos(chain, q).T @ f_tip
    return np.linalg.solve(M, rhs)


def kinetic_energy(chain: PlanarChain, q: np.ndarray, qd: np.ndarray) -> float:
    return float(0.5 * qd @ mass_matrix(chain, q) @ qd)


def potential_energy(chain: PlanarChain, q: np.ndarray) -> float:
    c = com_positions(chain, q)
    return float(sum(lk.mass * chain.gravity * c[i, 1] for i, lk in enumerate(chain.links)))


def total_energy(chain: PlanarChain, q: np.ndarray, qd: np.ndarray) -> float:
    return kinetic_energy(chain, q, qd) + potential_energy(chain, q)
