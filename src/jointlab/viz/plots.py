"""Matplotlib figures (headless-safe) for the README and CI artifacts."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ..actuators.actuator import JointSimResult  # noqa: E402
from ..actuators.cycloidal import CycloidalDrive  # noqa: E402
from ..actuators.sweep import SweepResult  # noqa: E402
from ..robot.kinematics import joint_positions, velocity_ellipse, workspace_grid  # noqa: E402
from ..robot.model import PlanarChain  # noqa: E402
from ..robot.simulation import SimLog  # noqa: E402
from ..robot.sizing import JointSelection, TaskProfile  # noqa: E402

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
    }
)
C = ["#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"]


def _save(fig, path: str | Path | None) -> plt.Figure:
    if path is not None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_sweep(res: SweepResult, path=None, title: str = "") -> plt.Figure:
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    r = res.ratio
    ax[0].plot(r, res.peak_torque, color=C[0], label="peak output torque")
    ax[0].plot(r, res.cont_torque, "--", color=C[0], label="continuous torque")
    ax[0].set_xlabel("gear ratio N")
    ax[0].set_ylabel("torque [N m]")
    a2 = ax[0].twinx()
    a2.plot(r, res.reflected_inertia * 1e3, color=C[1], label="reflected inertia")
    a2.set_ylabel("reflected inertia [g m^2]", color=C[1])
    a2.grid(False)
    ax[0].legend(loc="upper left", fontsize=7)
    if res.best_index is not None:
        ax[0].axvline(res.ratio[res.best_index], color="k", ls=":", lw=1)
    ax[0].set_title("torque vs. inertia trade-off")

    ax[1].plot(r, res.efficiency * 100, color=C[2])
    ax[1].set_xlabel("gear ratio N")
    ax[1].set_ylabel("gearbox efficiency [%]")
    ax[1].set_title("planetary efficiency (stage jumps)")
    a3 = ax[1].twinx()
    a3.plot(r, res.max_speed, color=C[3])
    a3.set_ylabel("no-load output speed [rad/s]", color=C[3])
    a3.grid(False)

    ax[2].scatter(
        res.reflected_inertia * 1e3, res.torque_density, c="#cbd5e1", s=14, label="all ratios"
    )
    m = res.pareto
    ax[2].scatter(
        res.reflected_inertia[m] * 1e3, res.torque_density[m], c=C[0], s=16, label="Pareto-optimal"
    )
    f = res.feasible & m
    ax[2].scatter(
        res.reflected_inertia[f] * 1e3,
        res.torque_density[f],
        facecolors="none",
        edgecolors=C[2],
        s=50,
        label="meets joint spec",
    )
    if res.best_index is not None:
        b = res.best_index
        ax[2].scatter(
            [res.reflected_inertia[b] * 1e3],
            [res.torque_density[b]],
            marker="*",
            s=220,
            c=C[1],
            label=f"chosen N={res.ratio[b]:.1f}",
            zorder=5,
        )
    ax[2].set_xlabel("reflected inertia [g m^2]")
    ax[2].set_ylabel("torque density [N m/kg]")
    ax[2].set_title("Pareto front")
    ax[2].legend(fontsize=7)
    fig.suptitle(title or f"Gear-ratio sweep - {res.motor}")
    fig.tight_layout()
    return _save(fig, path)


def plot_cycloid(drive: CycloidalDrive, path=None) -> plt.Figure:
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
    prof = drive.profile() * 1e3
    pitch = drive.pitch_curve() * 1e3
    ax[0].plot(*np.vstack([prof, prof[:1]]).T, color=C[0], lw=1.6, label="disc profile")
    ax[0].plot(
        *np.vstack([pitch, pitch[:1]]).T, color="#94a3b8", lw=0.8, ls="--", label="pitch curve"
    )
    R, rr, e = (drive.pin_circle_radius * 1e3, drive.pin_radius * 1e3, drive.eccentricity * 1e3)
    for k in range(drive.n_pins):
        a = 2 * np.pi * k / drive.n_pins
        ax[0].add_patch(
            plt.Circle((R * np.cos(a) - e, R * np.sin(a)), rr, fill=False, color=C[1], lw=1)
        )
    ax[0].set_aspect("equal")
    ax[0].set_title(
        f"cycloidal disc: {drive.n_pins} pins, {drive.n_lobes} lobes, i = {drive.ratio:g}:1"
    )
    ax[0].set_xlabel("x [mm]")
    ax[0].set_ylabel("y [mm]")
    ax[0].legend(fontsize=7, loc="lower right")
    kappa = 1.0 / (drive.pitch_curvature_radius(4000) * 1e3)
    t = np.linspace(0, 360, kappa.size, endpoint=False)
    ax[1].plot(t, kappa, color=C[0], lw=1)
    ax[1].axhline(
        1.0 / rr, color=C[1], ls="--", label=f"undercut limit 1/r_pin = {1 / rr:.2f} 1/mm"
    )
    ax[1].axhline(
        1.0 / (drive.min_convex_curvature_radius() * 1e3),
        color=C[2],
        ls=":",
        label="max convex curvature",
    )
    ax[1].set_xlabel("profile parameter t [deg]")
    ax[1].set_ylabel("pitch-curve curvature [1/mm] (+ = convex)")
    ax[1].set_title("undercut check: convex curvature < 1 / pin radius")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, path)


def plot_joint_responses(results: Sequence[tuple[str, JointSimResult]], path=None) -> plt.Figure:
    n = len(results)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.4 * nrow), squeeze=False)
    ax = axs.ravel()
    for extra in ax[n:]:
        extra.axis("off")
    for a, (name, r) in zip(ax[:n], results, strict=True):
        a.plot(r.t, r.q_ref, "k--", lw=1, label="reference")
        a.plot(r.t, r.q, color=C[0], label="output angle")
        a.set_title(name)
        a.set_xlabel("t [s]")
        a.set_ylabel("angle [rad]")
        a2 = a.twinx()
        a2.plot(r.t, r.tau_t, color=C[1], alpha=0.5, lw=0.8)
        a2.set_ylabel("transmission torque [N m]", color=C[1])
        a2.grid(False)
        a.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return _save(fig, path)


def plot_tracking(log: SimLog, path=None, title: str = "") -> plt.Figure:
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    ax[0, 0].plot(log.x_ref[:, 0], log.x_ref[:, 1], "k--", lw=1, label="reference")
    ax[0, 0].plot(log.x[:, 0], log.x[:, 1], color=C[0], lw=1, label="foot")
    ax[0, 0].set_aspect("equal")
    ax[0, 0].set_title("foot path (relative to hip)")
    ax[0, 0].set_xlabel("x [m]")
    ax[0, 0].set_ylabel("y [m]")
    ax[0, 0].legend(fontsize=7)
    ax[0, 1].plot(log.t, log.tracking_error * 1e3, color=C[0])
    push = np.linalg.norm(log.f_dist, axis=1) > 0
    if push.any():
        ax[0, 1].axvspan(
            log.t[push][0], log.t[push][-1], color=C[1], alpha=0.2, label="push disturbance"
        )
        ax[0, 1].legend(fontsize=7)
    ax[0, 1].set_title(f"tip tracking error (RMS {log.rms_tracking_error(0.5) * 1e3:.1f} mm)")
    ax[0, 1].set_xlabel("t [s]")
    ax[0, 1].set_ylabel("error [mm]")
    for j in range(log.q.shape[1]):
        ax[1, 0].plot(log.t, log.tau_trans[:, j], color=C[j], label=f"joint {j + 1} output")
        ax[1, 0].plot(
            log.t, log.tau_cmd[:, j], color=C[j], ls=":", lw=0.8, label=f"joint {j + 1} command"
        )
    ax[1, 0].set_title("joint torques")
    ax[1, 0].set_xlabel("t [s]")
    ax[1, 0].set_ylabel("torque [N m]")
    ax[1, 0].legend(fontsize=7, ncol=2)
    ax[1, 1].plot(log.t, log.f_contact[:, 1], color=C[2], label="normal GRF")
    ax[1, 1].plot(log.t, log.f_contact[:, 0], color=C[3], label="tangential GRF")
    ax[1, 1].set_title("ground reaction force")
    ax[1, 1].set_xlabel("t [s]")
    ax[1, 1].set_ylabel("force [N]")
    ax[1, 1].legend(fontsize=7)
    fig.suptitle(title or f"{log.meta.get('controller', '')} - stepping on a treadmill")
    fig.tight_layout()
    return _save(fig, path)


def plot_estimation(log: SimLog, dt: float, path=None, joint: int = 1) -> plt.Figure:
    fd = np.gradient(log.q_meas[:, joint], dt)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    n = len(log.t)
    sl = slice(n // 4, min(n, n // 4 + int(0.5 / dt)))
    ax[0].plot(log.t[sl], fd[sl], color="#cbd5e1", lw=0.8, label="finite difference")
    ax[0].plot(log.t[sl], log.qd[sl, joint], "k", lw=1.2, label="true")
    ax[0].plot(log.t[sl], log.qd_hat[sl, joint], color=C[0], lw=1.0, label="Kalman")
    ax[0].set_title(f"joint {joint + 1} velocity estimate")
    ax[0].set_xlabel("t [s]")
    ax[0].set_ylabel("rad/s")
    ax[0].legend(fontsize=7)
    e_kf = log.qd_hat[:, joint] - log.qd[:, joint]
    e_fd = fd - log.qd[:, joint]
    bins = np.linspace(-2, 2, 81)
    ax[1].hist(e_fd, bins=bins, color="#cbd5e1", label=f"FD  rms={np.std(e_fd):.3f}")
    ax[1].hist(e_kf, bins=bins, color=C[0], alpha=0.8, label=f"KF  rms={np.std(e_kf):.3f}")
    ax[1].set_title("velocity error distribution")
    ax[1].set_xlabel("error [rad/s]")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, path)


def plot_workspace(chain: PlanarChain, path=None, q_show: np.ndarray | None = None) -> plt.Figure:
    pts, w = workspace_grid(chain, 70)
    fig, ax = plt.subplots(figsize=(5.6, 5))
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=w, s=3, cmap="viridis")
    fig.colorbar(sc, ax=ax, label="manipulability sqrt(det(J J^T))")
    q_show = np.array([-1.9, 1.4]) if q_show is None else q_show
    P = joint_positions(chain, q_show)
    ax.plot(P[:, 0], P[:, 1], "o-", color="k", lw=3)
    ell = velocity_ellipse(chain, q_show) * 0.25 + P[-1]
    ax.plot(ell[:, 0], ell[:, 1], color=C[1], label="velocity ellipse (scaled)")
    ax.set_aspect("equal")
    ax.set_title(f"{chain.name}: workspace & manipulability")
    ax.legend(fontsize=7, loc="upper right")
    return _save(fig, path)


def plot_requirements(
    profile: TaskProfile, sels: Sequence[JointSelection], path=None
) -> plt.Figure:
    fig, ax = plt.subplots(1, len(sels), figsize=(5.2 * len(sels), 3.8))
    ax = np.atleast_1d(ax)
    for j, (a, s) in enumerate(zip(ax, sels, strict=True)):
        act = s.actuator
        w = np.linspace(0, act.max_speed, 200)
        env = act.output_torque_envelope(w)
        a.fill_between(w, -env, env, color=C[0], alpha=0.12, label="peak envelope")
        a.plot(w, env, color=C[0])
        a.plot(w, -env, color=C[0])
        a.axhline(act.continuous_torque, color=C[2], ls="--", lw=1, label="continuous")
        a.axhline(-act.continuous_torque, color=C[2], ls="--", lw=1)
        tau_out = profile.tau[:, j] + act.reflected_inertia * profile.qdd[:, j]
        a.plot(
            np.abs(profile.qd[:, j]),
            tau_out,
            ".",
            color=C[1],
            ms=2,
            label="gait demand (incl. rotor inertia)",
        )
        a.set_xlim(0, max(3 * np.abs(profile.qd[:, j]).max(), 1))
        a.set_xlabel("|joint speed| [rad/s]")
        a.set_ylabel("joint torque [N m]")
        a.set_title(act.label)
        a.legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, path)
