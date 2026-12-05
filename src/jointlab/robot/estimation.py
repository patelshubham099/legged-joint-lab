"""State estimation: sensor models and a Kalman filter for joint position/velocity.

Sensors
-------
- Incremental/absolute **encoder** on each joint output: quantised to
  ``2 pi / counts`` plus white noise.
- **Rate gyros** (IMU-like) on each link measuring absolute link angular rate; the
  joint rate is the difference of adjacent link rates (base is fixed), so its noise
  variance adds up.

Filter
------
Per joint, a constant-acceleration (white-jerk) model with state ``[theta, omega, alpha]``::

    F = [[1, dt, dt^2/2], [0, 1, dt], [0, 0, 1]]
    Q = s_j * [[dt^5/20, dt^4/8, dt^3/6], [dt^4/8, dt^3/3, dt^2/2], [dt^3/6, dt^2/2, dt]]

Measurements: encoder angle (``R = sigma_enc^2 + delta^2/12``) and optionally the
gyro-derived joint rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class KalmanFilter:
    """Linear discrete Kalman filter."""

    def __init__(
        self,
        F: np.ndarray,
        H: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray,
        x0: np.ndarray,
        P0: np.ndarray,
    ) -> None:
        self.F, self.H, self.Q, self.R = F, H, Q, R
        self.x = x0.astype(float).copy()
        self.P = P0.astype(float).copy()

    def predict(self) -> np.ndarray:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z: np.ndarray, H: np.ndarray | None = None, R: np.ndarray | None = None):
        H = self.H if H is None else H
        R = self.R if R is None else R
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S, H @ self.P).T
        self.x = self.x + K @ y
        eye = np.eye(len(self.x))
        IKH = eye - K @ H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T  # Joseph form
        return self.x


@dataclass
class SensorSuite:
    encoder_counts: int = 4096  # per output revolution
    encoder_noise: float = 2e-4  # [rad]
    gyro_noise: float = 0.02  # [rad/s] per link
    gyro_bias: float = 0.0
    use_gyro: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    @property
    def encoder_resolution(self) -> float:
        return 2 * np.pi / self.encoder_counts

    def read_encoders(self, q: np.ndarray) -> np.ndarray:
        d = self.encoder_resolution
        return np.round(q / d) * d + self.rng.normal(0.0, self.encoder_noise, q.shape)

    def read_joint_rates(self, qd: np.ndarray) -> np.ndarray:
        """Joint rates reconstructed from link gyros (absolute link rate differences)."""
        w = np.cumsum(qd)
        w_meas = w + self.gyro_bias + self.rng.normal(0.0, self.gyro_noise, w.shape)
        return np.diff(np.r_[0.0, w_meas])

    def joint_rate_sigma(self, n: int) -> np.ndarray:
        s = np.full(n, np.sqrt(2.0) * self.gyro_noise)
        s[0] = self.gyro_noise
        return s


class JointStateEstimator:
    """Bank of per-joint constant-acceleration Kalman filters."""

    def __init__(
        self,
        n: int,
        dt: float,
        sensors: SensorSuite,
        jerk_psd: float = 5e3,
        q0: np.ndarray | None = None,
    ) -> None:
        self.n, self.dt, self.sensors = n, dt, sensors
        F = np.array([[1, dt, dt**2 / 2], [0, 1, dt], [0, 0, 1]])
        Q = jerk_psd * np.array(
            [
                [dt**5 / 20, dt**4 / 8, dt**3 / 6],
                [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                [dt**3 / 6, dt**2 / 2, dt],
            ]
        )
        r_enc = sensors.encoder_noise**2 + sensors.encoder_resolution**2 / 12
        sig_rate = sensors.joint_rate_sigma(n)
        self.filters = []
        q0 = np.zeros(n) if q0 is None else q0
        for j in range(n):
            if sensors.use_gyro:
                H = np.array([[1.0, 0, 0], [0, 1.0, 0]])
                R = np.diag([r_enc, sig_rate[j] ** 2])
            else:
                H = np.array([[1.0, 0, 0]])
                R = np.array([[r_enc]])
            self.filters.append(
                KalmanFilter(F, H, Q, R, np.array([q0[j], 0.0, 0.0]), np.diag([1e-4, 1e-2, 1.0]))
            )

    def step(self, q_meas: np.ndarray, qd_meas: np.ndarray | None = None):
        q_hat = np.zeros(self.n)
        qd_hat = np.zeros(self.n)
        for j, kf in enumerate(self.filters):
            kf.predict()
            if self.sensors.use_gyro and qd_meas is not None:
                z = np.array([q_meas[j], qd_meas[j]])
            else:
                z = np.array([q_meas[j]])
            x = kf.update(z)
            q_hat[j], qd_hat[j] = x[0], x[1]
        return q_hat, qd_hat


class FiniteDifferenceEstimator:
    """Baseline: raw encoder + backward-difference velocity (what a naive loop would do)."""

    def __init__(self, n: int, dt: float, q0: np.ndarray | None = None) -> None:
        self.dt = dt
        self.prev = np.zeros(n) if q0 is None else q0.copy()

    def step(self, q_meas: np.ndarray, qd_meas: np.ndarray | None = None):
        qd = (q_meas - self.prev) / self.dt
        self.prev = q_meas.copy()
        return q_meas.copy(), qd
