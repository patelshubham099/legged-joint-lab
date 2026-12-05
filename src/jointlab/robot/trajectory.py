"""Trajectory generation: cubic, quintic / minimum-jerk, splines, Cartesian paths and a
periodic stepping gait for a leg on a fixed-hip stand."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from .kinematics import ik_analytic, jacobian_dot, jacobian_pos
from .model import PlanarChain


@dataclass(frozen=True)
class PolyTrajectory:
    """Vector polynomial ``p(t) = sum_k c_k t^k`` on ``[0, T]`` (held constant outside)."""

    coeffs: np.ndarray  # (order+1, dim), lowest power first
    duration: float

    def __call__(self, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        tt = np.clip(np.atleast_1d(np.asarray(t, dtype=float)), 0.0, self.duration)
        k = np.arange(self.coeffs.shape[0])
        P = tt[:, None] ** k[None, :]
        dk = k[1:]
        V = dk[None, :] * tt[:, None] ** (dk - 1)[None, :]
        ddk = k[2:]
        A = (ddk * (ddk - 1))[None, :] * tt[:, None] ** (ddk - 2)[None, :]
        p = P @ self.coeffs
        v = V @ self.coeffs[1:]
        a = A @ self.coeffs[2:]
        if np.ndim(t) == 0:
            return p[0], v[0], a[0]
        return p, v, a


def cubic(q0, q1, duration: float, v0=0.0, v1=0.0) -> PolyTrajectory:
    q0, q1 = np.atleast_1d(q0).astype(float), np.atleast_1d(q1).astype(float)
    v0 = np.broadcast_to(v0, q0.shape).astype(float)
    v1 = np.broadcast_to(v1, q0.shape).astype(float)
    T = duration
    c0, c1 = q0, v0
    c2 = (3 * (q1 - q0) - (2 * v0 + v1) * T) / T**2
    c3 = (-2 * (q1 - q0) + (v0 + v1) * T) / T**3
    return PolyTrajectory(np.vstack([c0, c1, c2, c3]), T)


def quintic(q0, q1, duration: float, v0=0.0, v1=0.0, a0=0.0, a1=0.0) -> PolyTrajectory:
    q0, q1 = np.atleast_1d(q0).astype(float), np.atleast_1d(q1).astype(float)
    sh = q0.shape
    v0, v1, a0, a1 = (np.broadcast_to(x, sh).astype(float) for x in (v0, v1, a0, a1))
    T = duration
    A = np.array(
        [
            [T**3, T**4, T**5],
            [3 * T**2, 4 * T**3, 5 * T**4],
            [6 * T, 12 * T**2, 20 * T**3],
        ]
    )
    rhs = np.vstack(
        [
            q1 - q0 - v0 * T - 0.5 * a0 * T**2,
            v1 - v0 - a0 * T,
            a1 - a0,
        ]
    )
    c345 = np.linalg.solve(A, rhs)
    return PolyTrajectory(np.vstack([q0, v0, 0.5 * a0, c345]), T)


def minimum_jerk(q0, q1, duration: float) -> PolyTrajectory:
    """Rest-to-rest minimum-jerk path (Flash & Hogan, 1985) == quintic with zero BCs."""
    return quintic(q0, q1, duration)


def via_point_spline(times: np.ndarray, points: np.ndarray):
    """Clamped (zero end-velocity) cubic spline through via points; returns f(t)->(p,v,a)."""
    cs = CubicSpline(times, points, axis=0, bc_type="clamped")

    def f(t):
        tt = np.clip(t, times[0], times[-1])
        return cs(tt), cs(tt, 1), cs(tt, 2)

    return f


def cartesian_line(p0, p1, duration: float):
    """Straight Cartesian segment with a minimum-jerk timing law s(t)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    s = minimum_jerk(0.0, 1.0, duration)

    def f(t):
        sp, sv, sa = s(t)
        d = p1 - p0
        if np.ndim(t) == 0:
            return p0 + sp[0] * d, sv[0] * d, sa[0] * d
        return p0 + sp[:, :1] * d, sv[:, :1] * d, sa[:, :1] * d

    return f


def cartesian_to_joint(
    chain: PlanarChain, p: np.ndarray, v: np.ndarray, a: np.ndarray, elbow: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map a Cartesian tip trajectory (N, 2) to joint q, qd, qdd via IK and the Jacobian:
    ``qd = J^-1 v``, ``qdd = J^-1 (a - J_dot qd)``."""
    p, v, a = np.atleast_2d(p), np.atleast_2d(v), np.atleast_2d(a)
    q = np.array([ik_analytic(chain, pi, elbow) for pi in p])
    qd = np.zeros_like(q)
    qdd = np.zeros_like(q)
    for k in range(len(q)):
        J = jacobian_pos(chain, q[k])
        qd[k] = np.linalg.solve(J, v[k])
        qdd[k] = np.linalg.solve(J, a[k] - jacobian_dot(chain, q[k], qd[k])[:2] @ qd[k])
    return q, qd, qdd


@dataclass(frozen=True)
class SteppingGait:
    """Periodic foot trajectory (relative to the hip) for a leg on a treadmill-style stand.

    Stance: the foot sweeps backwards along the ground at constant speed while pushing
    with a half-sine vertical ground-reaction force whose cycle-average supports
    ``body_mass_share``. Swing: quintic in x matching the stance velocity at both ends
    and a smooth ``64 s^3 (1-s)^3`` lift profile in y.
    """

    period: float = 0.5
    duty: float = 0.5
    step_length: float = 0.12
    step_height: float = 0.06
    ground_y: float = -0.33
    x_offset: float = 0.0
    body_mass_share: float = 2.5  # [kg] carried by this leg
    gravity: float = 9.81

    @property
    def stance_speed(self) -> float:
        return self.step_length / (self.duty * self.period)

    @property
    def peak_grf(self) -> float:
        return np.pi * self.body_mass_share * self.gravity / (2 * self.duty)

    def __call__(self, t: float):
        """Return ``(p, v, a, in_stance, F_grf_desired)`` at time ``t``."""
        T, b, L = self.period, self.duty, self.step_length
        ph = (t % T) / T
        vs = -self.stance_speed
        if ph < b:  # stance
            s = ph / b
            p = np.array([self.x_offset + L / 2 - L * s, self.ground_y])
            v = np.array([vs, 0.0])
            a = np.zeros(2)
            F = np.array([0.0, self.peak_grf * np.sin(np.pi * s)])
            return p, v, a, True, F
        ts = (ph - b) * T
        Tsw = (1 - b) * T
        qx = quintic(self.x_offset - L / 2, self.x_offset + L / 2, Tsw, v0=vs, v1=vs)
        xs, vx, ax = qx(ts)
        s = ts / Tsw
        bump = 64 * s**3 * (1 - s) ** 3
        dbump = 64 * (3 * s**2 * (1 - s) ** 3 - 3 * s**3 * (1 - s) ** 2) / Tsw
        ddbump = (
            64 * (6 * s * (1 - s) ** 3 - 18 * s**2 * (1 - s) ** 2 + 6 * s**3 * (1 - s)) / Tsw**2
        )
        H = self.step_height
        p = np.array([xs[0], self.ground_y + H * bump])
        v = np.array([vx[0], H * dbump])
        a = np.array([ax[0], H * ddbump])
        return p, v, a, False, np.zeros(2)

    def sample(self, t: np.ndarray):
        out = [self(ti) for ti in t]
        p = np.array([o[0] for o in out])
        v = np.array([o[1] for o in out])
        a = np.array([o[2] for o in out])
        c = np.array([o[3] for o in out])
        F = np.array([o[4] for o in out])
        return p, v, a, c, F
