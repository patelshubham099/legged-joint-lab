"""Closed-loop robot simulation with geared actuators, sensors and a Kalman filter in the loop.

Plant (per joint ``j``; output-referred motor angle ``phi_j``)::

    J_r,j phi_dd_j = N_j Kt_j i_j - tau_t,j - tau_f,j
    M(q) q_dd + h(q, q_d) = tau_t - b_j q_d + J^T (F_contact + F_disturbance)

The controller runs at ``1/dt`` with zero-order hold, reading *noisy, quantised*
sensors through an estimator; the plant is integrated with RK4 at ``dt/substeps``.
Current commands are limited by each motor's peak current and back-EMF envelope.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..actuators.actuator import JointActuator
from .control import Controller, Reference
from .dynamics import bias_forces, mass_matrix
from .estimation import FiniteDifferenceEstimator, JointStateEstimator, SensorSuite
from .kinematics import fk, ik_analytic, jacobian_dot, jacobian_pos, joint_positions
from .model import PlanarChain
from .trajectory import SteppingGait


@dataclass
class GroundContact:
    """Penalty ground (spring-damper normal, viscous-Coulomb tangential), optional treadmill."""

    height: float = -0.33
    stiffness: float = 3.0e4  # [N/m]
    damping: float = 300.0  # [N s/m]
    friction_coeff: float = 0.8
    tangential_damping: float = 400.0
    belt_speed: float = 0.0  # treadmill belt velocity along x [m/s]

    def force(self, p: np.ndarray, v: np.ndarray) -> np.ndarray:
        pen = self.height - p[1]
        if pen <= 0.0:
            return np.zeros(2)
        fn = max(0.0, self.stiffness * pen - self.damping * v[1])
        ft = -self.tangential_damping * (v[0] - self.belt_speed)
        ft = float(np.clip(ft, -self.friction_coeff * fn, self.friction_coeff * fn))
        return np.array([ft, fn])


@dataclass
class SimLog:
    t: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    q_hat: np.ndarray
    qd_hat: np.ndarray
    q_meas: np.ndarray
    q_ref: np.ndarray
    qd_ref: np.ndarray
    x: np.ndarray
    x_ref: np.ndarray
    tau_cmd: np.ndarray
    tau_trans: np.ndarray
    current: np.ndarray
    temperature: np.ndarray
    f_contact: np.ndarray
    f_dist: np.ndarray
    meta: dict = field(default_factory=dict)

    @property
    def tracking_error(self) -> np.ndarray:
        """Cartesian tip error norm [m]."""
        return np.linalg.norm(self.x - self.x_ref, axis=1)

    def _mask(self, t_from: float) -> np.ndarray:
        m = self.t >= t_from
        return m if m.any() else np.ones_like(m)

    def rms_tracking_error(self, t_from: float = 0.0) -> float:
        m = self._mask(t_from)
        return float(np.sqrt(np.mean(self.tracking_error[m] ** 2)))

    def summary(self, t_from: float = 0.0) -> dict:
        m = self._mask(t_from)
        return {
            "rms_tip_error_mm": 1e3 * self.rms_tracking_error(t_from),
            "max_tip_error_mm": 1e3 * float(self.tracking_error[m].max()),
            "peak_joint_torque_Nm": np.abs(self.tau_trans[m]).max(axis=0).round(2).tolist(),
            "peak_current_A": np.abs(self.current[m]).max(axis=0).round(2).tolist(),
            "max_winding_temp_C": self.temperature.max(axis=0).round(2).tolist(),
            "rms_velocity_estimation_error": np.sqrt(
                np.mean((self.qd_hat[m] - self.qd[m]) ** 2, axis=0)
            )
            .round(4)
            .tolist(),
        }


RefFn = Callable[[float], Reference]
ForceFn = Callable[[float], np.ndarray]


def simulate(
    chain: PlanarChain,
    actuators: Sequence[JointActuator],
    controller: Controller,
    reference: RefFn,
    t_end: float = 2.0,
    dt: float = 1e-3,
    substeps: int = 5,
    q0: np.ndarray | None = None,
    sensors: SensorSuite | None = None,
    estimator: str = "kalman",
    ground: GroundContact | None = None,
    disturbance: ForceFn | None = None,
    joint_damping: float = 0.02,
    t_amb: float = 25.0,
) -> SimLog:
    n = chain.n
    if len(actuators) != n:
        raise ValueError("need one actuator per joint")
    sensors = sensors or SensorSuite()
    r0 = reference(0.0)
    q = np.array(r0.q if q0 is None else q0, dtype=float)
    qd = np.zeros(n)
    # pre-load the transmissions with the initial static torque so we start in equilibrium
    phi = q.copy()
    phid = np.zeros(n)
    ratio = np.array([a.ratio for a in actuators])
    kt = np.array([a.motor.kt for a in actuators])
    jr = np.array([a.reflected_inertia for a in actuators])
    temp = np.full(n, t_amb)
    dist = disturbance or (lambda t: np.zeros(2))

    if estimator == "kalman":
        est: JointStateEstimator | FiniteDifferenceEstimator = JointStateEstimator(
            n, dt, sensors, q0=q
        )
    elif estimator == "finite-difference":
        est = FiniteDifferenceEstimator(n, dt, q0=q)
    elif estimator == "perfect":
        est = None  # type: ignore[assignment]
    else:
        raise ValueError(f"unknown estimator {estimator!r}")

    def deriv(t, q, qd, phi, phid, cur):
        taut = np.array(
            [a.transmission_torque(phi[j], q[j], phid[j], qd[j]) for j, a in enumerate(actuators)]
        )
        fr = np.array([a.friction(phid[j], taut[j]) for j, a in enumerate(actuators)])
        phidd = (ratio * kt * cur - taut - fr) / jr
        p = fk(chain, q)[:2]
        J = jacobian_pos(chain, q)
        v = J @ qd
        fc = ground.force(p, v) if ground is not None else np.zeros(2)
        F = fc + dist(t)
        rhs = taut - joint_damping * qd - bias_forces(chain, q, qd) + J.T @ F
        qdd = np.linalg.solve(mass_matrix(chain, q), rhs)
        return qd, qdd, phid, phidd, taut, fc

    steps = int(round(t_end / dt))
    rec: dict[str, list] = {
        k: []
        for k in (
            "t",
            "q",
            "qd",
            "qh",
            "qdh",
            "qm",
            "qr",
            "qdr",
            "x",
            "xr",
            "tc",
            "tt",
            "i",
            "T",
            "fc",
            "fd",
        )
    }
    h = dt / substeps
    for k in range(steps + 1):
        t = k * dt
        qm = sensors.read_encoders(q)
        qdm = sensors.read_joint_rates(qd)
        if est is None:
            qh, qdh = q.copy(), qd.copy()
        else:
            qh, qdh = est.step(qm, qdm)
        ref = reference(t)
        tau_cmd = controller.compute(qh, qdh, ref, dt)
        cur = np.array(
            [
                a.saturate_current(a.current_for_torque(tau_cmd[j]), phid[j])
                for j, a in enumerate(actuators)
            ]
        )
        _, _, _, _, taut, fc = deriv(t, q, qd, phi, phid, cur)
        xr = ref.x if ref.x is not None else fk(chain, ref.q)[:2]
        for key, val in (
            ("t", t),
            ("q", q.copy()),
            ("qd", qd.copy()),
            ("qh", qh),
            ("qdh", qdh),
            ("qm", qm),
            ("qr", ref.q),
            ("qdr", ref.qd),
            ("x", fk(chain, q)[:2]),
            ("xr", xr),
            ("tc", tau_cmd),
            ("tt", taut),
            ("i", cur),
            ("T", temp.copy()),
            ("fc", fc),
            ("fd", dist(t)),
        ):
            rec[key].append(val)
        if k == steps:
            break
        for s in range(substeps):
            ts = t + s * h
            k1 = deriv(ts, q, qd, phi, phid, cur)
            k2 = deriv(
                ts + h / 2,
                q + h / 2 * k1[0],
                qd + h / 2 * k1[1],
                phi + h / 2 * k1[2],
                phid + h / 2 * k1[3],
                cur,
            )
            k3 = deriv(
                ts + h / 2,
                q + h / 2 * k2[0],
                qd + h / 2 * k2[1],
                phi + h / 2 * k2[2],
                phid + h / 2 * k2[3],
                cur,
            )
            k4 = deriv(
                ts + h, q + h * k3[0], qd + h * k3[1], phi + h * k3[2], phid + h * k3[3], cur
            )
            q = q + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            qd = qd + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            phi = phi + h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
            phid = phid + h / 6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        temp = np.array(
            [a.motor.thermal_step(temp[j], cur[j], dt, t_amb) for j, a in enumerate(actuators)]
        )

    arr = {k: np.array(v) for k, v in rec.items()}
    return SimLog(
        t=arr["t"],
        q=arr["q"],
        qd=arr["qd"],
        q_hat=arr["qh"],
        qd_hat=arr["qdh"],
        q_meas=arr["qm"],
        q_ref=arr["qr"],
        qd_ref=arr["qdr"],
        x=arr["x"],
        x_ref=arr["xr"],
        tau_cmd=arr["tc"],
        tau_trans=arr["tt"],
        current=arr["i"],
        temperature=arr["T"],
        f_contact=arr["fc"],
        f_dist=arr["fd"],
        meta={
            "controller": controller.name,
            "estimator": estimator,
            "actuators": [a.label for a in actuators],
            "chain": chain.name,
        },
    )


# --------------------------------------------------------------------------------------
# reference helpers
# --------------------------------------------------------------------------------------
def gait_reference(chain: PlanarChain, gait: SteppingGait, elbow: int = 1) -> RefFn:
    """Joint + Cartesian reference (with GRF feed-forward) from a stepping gait."""

    def ref(t: float) -> Reference:
        p, v, a, c, F = gait(t)
        q = ik_analytic(chain, p, elbow)
        J = jacobian_pos(chain, q)
        qd = np.linalg.solve(J, v)
        qdd = np.linalg.solve(J, a - jacobian_dot(chain, q, qd)[:2] @ qd)
        return Reference(q, qd, qdd, p, v, a, F if c else None, c)

    return ref


def push_disturbance(
    force: Sequence[float] = (25.0, 0.0), t0: float = 1.0, width: float = 0.05
) -> ForceFn:
    f = np.asarray(force, dtype=float)
    return lambda t: f if t0 <= t < t0 + width else np.zeros(2)


def leg_points_over_time(chain: PlanarChain, q: np.ndarray) -> np.ndarray:
    """``(T, n+1, 2)`` joint positions for animation."""
    return np.array([joint_positions(chain, qi) for qi in q])
