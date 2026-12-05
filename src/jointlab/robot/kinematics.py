"""Forward / inverse kinematics, Jacobians and manipulability for planar chains."""

from __future__ import annotations

import numpy as np

from .model import PlanarChain


def link_angles(q: np.ndarray) -> np.ndarray:
    return np.cumsum(q)


def joint_positions(chain: PlanarChain, q: np.ndarray) -> np.ndarray:
    """``(n+1, 2)`` positions of every joint plus the tip."""
    th = link_angles(np.asarray(q, dtype=float))
    steps = chain.lengths[:, None] * np.column_stack([np.cos(th), np.sin(th)])
    pts = np.vstack([np.zeros(2), np.cumsum(steps, axis=0)])
    return pts + np.asarray(chain.base)


def fk(chain: PlanarChain, q: np.ndarray) -> np.ndarray:
    """Tip pose ``[x, y, phi]`` (phi = absolute angle of the last link)."""
    p = joint_positions(chain, q)[-1]
    return np.array([p[0], p[1], float(np.sum(q))])


def jacobian(chain: PlanarChain, q: np.ndarray) -> np.ndarray:
    """Geometric Jacobian ``(3, n)``: rows d(x, y, phi)/dq."""
    q = np.asarray(q, dtype=float)
    th = link_angles(q)
    lx = chain.lengths * np.cos(th)
    ly = chain.lengths * np.sin(th)
    # d x / d q_j = - sum_{i>=j} l_i sin(theta_i)
    jx = -np.cumsum(ly[::-1])[::-1]
    jy = np.cumsum(lx[::-1])[::-1]
    return np.vstack([jx, jy, np.ones(chain.n)])


def jacobian_pos(chain: PlanarChain, q: np.ndarray) -> np.ndarray:
    return jacobian(chain, q)[:2]


def jacobian_dot(chain: PlanarChain, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
    """Time derivative of the geometric Jacobian ``(3, n)``."""
    th = link_angles(np.asarray(q, dtype=float))
    w = np.cumsum(np.asarray(qd, dtype=float))
    ax = chain.lengths * np.cos(th) * w
    ay = chain.lengths * np.sin(th) * w
    jdx = -np.cumsum(ax[::-1])[::-1]
    jdy = -np.cumsum(ay[::-1])[::-1]
    return np.vstack([jdx, jdy, np.zeros(chain.n)])


def tip_velocity(chain: PlanarChain, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
    return jacobian(chain, q) @ qd


# --------------------------------------------------------------------------------------
# inverse kinematics
# --------------------------------------------------------------------------------------
def ik_2link(l1: float, l2: float, x: float, y: float, elbow: int = 1) -> np.ndarray:
    """Analytic 2-link IK (law of cosines). ``elbow=+1`` gives ``q2 > 0``.

    Raises ``ValueError`` if the point is out of the annular workspace.
    """
    c2 = (x * x + y * y - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    if c2 < -1 - 1e-12 or c2 > 1 + 1e-12:
        raise ValueError(f"target ({x:.3f}, {y:.3f}) unreachable")
    c2 = float(np.clip(c2, -1.0, 1.0))
    s2 = elbow * np.sqrt(1 - c2 * c2)
    q2 = np.arctan2(s2, c2)
    q1 = np.arctan2(y, x) - np.arctan2(l2 * s2, l1 + l2 * c2)
    return np.array([q1, q2])


def ik_analytic(chain: PlanarChain, target: np.ndarray, elbow: int = 1) -> np.ndarray:
    """Closed-form IK for 2-link (position) or 3-link (position + orientation) chains."""
    t = np.asarray(target, dtype=float) - np.r_[chain.base, 0.0][: len(target)]
    L = chain.lengths
    if chain.n == 2:
        return ik_2link(L[0], L[1], t[0], t[1], elbow)
    if chain.n == 3:
        if len(target) < 3:
            raise ValueError("3-link analytic IK needs (x, y, phi)")
        wx = t[0] - L[2] * np.cos(t[2])
        wy = t[1] - L[2] * np.sin(t[2])
        q12 = ik_2link(L[0], L[1], wx, wy, elbow)
        return np.array([q12[0], q12[1], t[2] - q12[0] - q12[1]])
    raise NotImplementedError("analytic IK implemented for 2- and 3-link chains")


def ik_numeric(
    chain: PlanarChain,
    target: np.ndarray,
    q0: np.ndarray | None = None,
    damping: float = 1e-3,
    tol: float = 1e-9,
    max_iter: int = 200,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, int]:
    """Damped-least-squares (Levenberg-Marquardt) IK.

    ``target`` is ``(x, y)`` or ``(x, y, phi)``. Returns ``(q, converged, iterations)``.
    ``dq = J^T (J J^T + lambda^2 I)^{-1} e``.
    """
    target = np.asarray(target, dtype=float)
    m = len(target)
    q = np.zeros(chain.n) + 0.3 if q0 is None else np.array(q0, dtype=float)
    W = np.eye(m) if weights is None else np.diag(weights)
    for it in range(1, max_iter + 1):
        e = target - fk(chain, q)[:m]
        if m == 3:
            e[2] = (e[2] + np.pi) % (2 * np.pi) - np.pi
        if np.linalg.norm(e) < tol:
            return q, True, it
        J = jacobian(chain, q)[:m]
        JW = W @ J
        dq = JW.T @ np.linalg.solve(JW @ JW.T + damping**2 * np.eye(m), W @ e)
        q = q + dq
    e = target - fk(chain, q)[:m]
    return q, bool(np.linalg.norm(e) < 1e3 * tol), max_iter


# --------------------------------------------------------------------------------------
# manipulability / singularity analysis
# --------------------------------------------------------------------------------------
def manipulability(chain: PlanarChain, q: np.ndarray, pos_only: bool = True) -> float:
    """Yoshikawa manipulability ``w = sqrt(det(J J^T))``."""
    J = jacobian(chain, q)[:2] if pos_only else jacobian(chain, q)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


def condition_number(chain: PlanarChain, q: np.ndarray) -> float:
    s = np.linalg.svd(jacobian_pos(chain, q), compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 1e-12 else float("inf")


def is_singular(chain: PlanarChain, q: np.ndarray, tol: float = 1e-6) -> bool:
    return manipulability(chain, q) < tol


def velocity_ellipse(chain: PlanarChain, q: np.ndarray, n: int = 100) -> np.ndarray:
    """Tip-velocity ellipse for unit joint-speed norm, as ``(n, 2)`` points."""
    J = jacobian_pos(chain, q)
    U, S, _ = np.linalg.svd(J)
    a = np.linspace(0, 2 * np.pi, n)
    return (U @ np.diag(S) @ np.vstack([np.cos(a), np.sin(a)])).T


def force_ellipse_axes(chain: PlanarChain, q: np.ndarray, tau_max: np.ndarray) -> np.ndarray:
    """Max tip force in x and y achievable with ``|tau_i| <= tau_max_i`` (box LP vertices).

    Returns ``[Fx_max, Fy_max]`` from the static map ``tau = J^T F``.
    """
    J = jacobian_pos(chain, q)
    out = []
    for d in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
        t = J.T @ d  # torque per unit force along d
        with np.errstate(divide="ignore"):
            out.append(float(np.min(np.abs(tau_max) / np.maximum(np.abs(t), 1e-12))))
    return np.array(out)


def workspace_grid(chain: PlanarChain, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Sample joint space within limits; return tip points and manipulability."""
    lo = np.array(chain.q_min) if chain.q_min else -np.pi * np.ones(chain.n)
    hi = np.array(chain.q_max) if chain.q_max else np.pi * np.ones(chain.n)
    grids = np.meshgrid(*[np.linspace(lo[i], hi[i], n) for i in range(chain.n)], indexing="ij")
    Q = np.column_stack([g.ravel() for g in grids])
    pts = np.array([fk(chain, q)[:2] for q in Q])
    w = np.array([manipulability(chain, q) for q in Q])
    return pts, w
