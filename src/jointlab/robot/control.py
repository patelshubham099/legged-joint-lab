"""Robot controllers: joint PID, computed torque and task-space impedance.

All controllers share ``compute(q, qd, ref, dt) -> tau`` where ``q, qd`` are the
*estimated* joint states, ``ref`` a :class:`Reference` and ``tau`` the commanded joint
(actuator output) torques.

Contact feed-forward: if ``ref.f_contact`` holds the desired force the environment
should apply to the tip, the static torque that produces it is ``-J^T f``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dynamics import bias_forces, gravity_vector, mass_matrix
from .kinematics import fk, jacobian_dot, jacobian_pos
from .model import PlanarChain


@dataclass
class Reference:
    q: np.ndarray
    qd: np.ndarray
    qdd: np.ndarray
    x: np.ndarray | None = None
    xd: np.ndarray | None = None
    xdd: np.ndarray | None = None
    f_contact: np.ndarray | None = None
    in_contact: bool = False


def critically_damped(wn: float, inertia: float = 1.0) -> tuple[float, float]:
    """(kp, kd) for natural frequency ``wn`` [rad/s] and damping ratio 1 on ``inertia``."""
    return inertia * wn**2, 2.0 * inertia * wn


class Controller:
    name = "controller"

    def reset(self) -> None:  # pragma: no cover - default no state
        pass

    def compute(self, q, qd, ref: Reference, dt: float) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


def _contact_ff(chain: PlanarChain, q: np.ndarray, ref: Reference) -> np.ndarray:
    if ref.f_contact is None:
        return np.zeros(chain.n)
    return -jacobian_pos(chain, q).T @ ref.f_contact


@dataclass
class JointPID(Controller):
    chain: PlanarChain
    kp: np.ndarray
    kd: np.ndarray
    ki: np.ndarray = field(default_factory=lambda: np.zeros(0))
    gravity_comp: bool = True
    contact_ff: bool = True
    i_limit: float = 5.0  # anti-windup clamp on the integral torque [N m]
    name: str = "joint PID"

    def __post_init__(self) -> None:
        n = self.chain.n
        self.kp = np.broadcast_to(self.kp, n).astype(float)
        self.kd = np.broadcast_to(self.kd, n).astype(float)
        self.ki = np.broadcast_to(self.ki if np.size(self.ki) else 0.0, n).astype(float)
        self._integ = np.zeros(n)

    def reset(self) -> None:
        self._integ[:] = 0.0

    def compute(self, q, qd, ref: Reference, dt: float) -> np.ndarray:
        e = ref.q - q
        self._integ = np.clip(self._integ + self.ki * e * dt, -self.i_limit, self.i_limit)
        tau = self.kp * e + self.kd * (ref.qd - qd) + self._integ
        if self.gravity_comp:
            tau = tau + gravity_vector(self.chain, q)
        if self.contact_ff:
            tau = tau + _contact_ff(self.chain, q, ref)
        return tau


@dataclass
class ComputedTorque(Controller):
    """``tau = M(q)(qdd_d + Kd e_d + Kp e) + h(q, qd) - J^T f_d``.

    ``armature`` adds the actuators' reflected inertia to diag(M) so the feed-forward
    accounts for the motor rotors seen through the gearbox.
    """

    chain: PlanarChain
    kp: np.ndarray
    kd: np.ndarray
    armature: np.ndarray | None = None
    contact_ff: bool = True
    name: str = "computed torque"

    def compute(self, q, qd, ref: Reference, dt: float) -> np.ndarray:
        M = mass_matrix(self.chain, q)
        if self.armature is not None:
            M = M + np.diag(self.armature)
        v = ref.qdd + self.kd * (ref.qd - qd) + self.kp * (ref.q - q)
        tau = M @ v + bias_forces(self.chain, q, qd)
        if self.contact_ff:
            tau = tau + _contact_ff(self.chain, q, ref)
        return tau


@dataclass
class TaskSpaceImpedance(Controller):
    """Cartesian impedance (Hogan, 1985) at the tip:

    ``F = K (x_d - x) + D (xd_d - xd) [+ Lambda (xdd_d - J_dot qd)]``,
    ``tau = J^T (F - f_d) + g(q)``.
    """

    chain: PlanarChain
    stiffness: np.ndarray  # (2, 2) [N/m]
    damping: np.ndarray  # (2, 2) [N s/m]
    inertia_ff: bool = True
    armature: np.ndarray | None = None
    name: str = "task-space impedance"

    def __post_init__(self) -> None:
        self.stiffness = _as_2x2(self.stiffness)
        self.damping = _as_2x2(self.damping)

    def compute(self, q, qd, ref: Reference, dt: float) -> np.ndarray:
        if ref.x is None or ref.xd is None:
            raise ValueError("task-space impedance needs a Cartesian reference")
        J = jacobian_pos(self.chain, q)
        x = fk(self.chain, q)[:2]
        xd = J @ qd
        F = self.stiffness @ (ref.x - x) + self.damping @ (ref.xd - xd)
        if self.inertia_ff and ref.xdd is not None:
            M = mass_matrix(self.chain, q)
            if self.armature is not None:
                M = M + np.diag(self.armature)
            Minv = np.linalg.inv(M)
            JMJ = J @ Minv @ J.T
            if np.linalg.cond(JMJ) < 1e8:
                lam = np.linalg.inv(JMJ)
                F = F + lam @ (ref.xdd - jacobian_dot(self.chain, q, qd)[:2] @ qd)
        tau = J.T @ F + gravity_vector(self.chain, q)
        if ref.f_contact is not None:
            tau = tau - J.T @ ref.f_contact
        return tau


def _as_2x2(k) -> np.ndarray:
    k = np.asarray(k, dtype=float)
    if k.ndim == 0:
        return k * np.eye(2)
    if k.ndim == 1:
        return np.diag(k)
    return k


def diag2(kx: float, ky: float | None = None) -> np.ndarray:
    return np.diag([kx, kx if ky is None else ky])
