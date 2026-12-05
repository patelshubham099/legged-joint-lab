"""Static web dashboard builder: CI-generated interactive Plotly pages + a JS live sim.

``build_site(out_dir)`` runs the real Python models, writes self-contained Plotly HTML
fragments (Plotly loaded from its CDN), a ``data.json`` summary and copies the static
front-end (``index.html``, ``app.js``, ``style.css``). The output is a plain folder that
any static host (GitHub Pages) can serve - no server needed.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np

from ..actuators.actuator import impact_torque, make_actuator, simulate_joint, step_reference
from ..actuators.cycloidal import CycloidalDrive
from ..actuators.motor import MOTOR_LIBRARY
from ..actuators.sweep import sweep_ratio
from ..demo import CONTROLLERS, DemoConfig, DemoResult, run_demo
from ..robot.kinematics import joint_positions, workspace_grid
from ..robot.simulation import leg_points_over_time

try:  # plotly is an optional extra (``pip install jointlab[web]``)
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:  # pragma: no cover
    go = None

LAYOUT: dict[str, Any] = {
    "template": "plotly_white",
    "font": {"family": "Inter, system-ui, sans-serif", "size": 12},
    "margin": {"l": 50, "r": 20, "t": 50, "b": 40},
}
BLUE, RED, GREEN, PURPLE, ORANGE = "#2563eb", "#dc2626", "#16a34a", "#9333ea", "#ea580c"


def _require_plotly() -> None:
    if go is None:
        raise ImportError("plotly is required: pip install 'jointlab[web]'")


def _write(fig, path: Path) -> None:
    margin = dict(LAYOUT["margin"])
    if fig.layout.margin.b is not None:
        margin["b"] = fig.layout.margin.b
    fig.update_layout(**{**LAYOUT, "margin": margin})
    fig.write_html(
        path,
        include_plotlyjs="cdn",
        full_html=True,
        config={"displaylogo": False, "responsive": True},
    )


def fig_leg_animation(res: DemoResult, n_frames: int = 90):
    log = res.log
    idx = np.linspace(0, len(log.t) - 1, n_frames).astype(int)
    P = leg_points_over_time(res.chain, log.q[idx])
    gy = res.config.ground_y

    def frame_data(k):
        i = idx[k]
        f = log.f_contact[i] + log.f_dist[i]
        tip = P[k, -1]
        return [
            go.Scatter(
                x=P[k, :, 0],
                y=P[k, :, 1],
                mode="lines+markers",
                line={"color": BLUE, "width": 8},
                marker={"size": 12, "color": "#0f172a"},
                name="leg",
            ),
            go.Scatter(
                x=[tip[0], tip[0] + 0.002 * f[0]],
                y=[tip[1], tip[1] + 0.002 * f[1]],
                mode="lines",
                line={"color": RED, "width": 4},
                name="contact + push force",
            ),
        ]

    base = [
        go.Scatter(
            x=[-0.4, 0.4],
            y=[gy, gy],
            mode="lines",
            line={"color": "#475569", "width": 3},
            name="treadmill",
        ),
        go.Scatter(
            x=log.x_ref[:, 0],
            y=log.x_ref[:, 1],
            mode="lines",
            line={"color": "#94a3b8", "dash": "dash"},
            name="foot reference",
        ),
    ]
    fig = go.Figure(data=base + frame_data(0))
    fig.frames = [
        go.Frame(data=frame_data(k), traces=[2, 3], name=f"{log.t[idx[k]]:.2f}")
        for k in range(len(idx))
    ]
    fig.update_layout(
        title=f"2-DOF leg stepping on a treadmill - {log.meta['controller']}",
        xaxis={"range": [-0.4, 0.4], "title": "x [m]"},
        yaxis={"range": [-0.45, 0.15], "title": "y [m]", "scaleanchor": "x"},
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "direction": "left",
                "x": 0.0,
                "y": -0.12,
                "xanchor": "left",
                "yanchor": "top",
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 50, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {"mode": "immediate", "frame": {"duration": 0, "redraw": False}},
                        ],
                    },
                ],
            }
        ],
        sliders=[
            {
                "currentvalue": {"prefix": "t = ", "suffix": " s"},
                "x": 0.16,
                "len": 0.84,
                "steps": [
                    {
                        "label": fr.name,
                        "method": "animate",
                        "args": [
                            [fr.name],
                            {"mode": "immediate", "frame": {"duration": 0, "redraw": True}},
                        ],
                    }
                    for fr in fig.frames
                ],
            }
        ],
        height=600,
        margin={"b": 110},
    )
    return fig


def fig_time_series(res: DemoResult):
    log = res.log
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        subplot_titles=(
            "joint output torque [N m]",
            "motor current [A]",
            "ground reaction force [N]",
        ),
    )
    for j, c in zip(range(log.q.shape[1]), (BLUE, RED), strict=False):
        nm = ["hip", "knee"][j] if j < 2 else f"joint {j + 1}"
        fig.add_scatter(
            x=log.t, y=log.tau_trans[:, j], name=f"{nm} torque", line={"color": c}, row=1, col=1
        )
        fig.add_scatter(
            x=log.t,
            y=log.current[:, j],
            name=f"{nm} current",
            line={"color": c, "dash": "dot"},
            row=2,
            col=1,
        )
    fig.add_scatter(
        x=log.t, y=log.f_contact[:, 1], name="normal GRF", line={"color": GREEN}, row=3, col=1
    )
    fig.add_scatter(
        x=log.t, y=log.f_contact[:, 0], name="tangential GRF", line={"color": PURPLE}, row=3, col=1
    )
    fig.update_xaxes(title_text="t [s]", row=3, col=1)
    fig.update_layout(title="Actuator torques, currents and contact forces", height=720)
    return fig


def fig_controller_comparison(results: dict[str, DemoResult]):
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        subplot_titles=("tip tracking error [mm]", "foot path"),
    )
    colors = {"impedance": BLUE, "computed-torque": RED, "pid": GREEN}
    for name, r in results.items():
        log = r.log
        fig.add_scatter(
            x=log.t,
            y=log.tracking_error * 1e3,
            name=name,
            line={"color": colors.get(name, ORANGE)},
            row=1,
            col=1,
        )
        fig.add_scatter(
            x=log.x[:, 0],
            y=log.x[:, 1],
            name=f"{name} path",
            showlegend=False,
            line={"color": colors.get(name, ORANGE), "width": 1},
            row=1,
            col=2,
        )
    r0 = next(iter(results.values()))
    fig.add_scatter(
        x=r0.log.x_ref[:, 0],
        y=r0.log.x_ref[:, 1],
        name="reference",
        line={"color": "black", "dash": "dash"},
        row=1,
        col=2,
    )
    cfg = r0.config
    fig.add_vrect(
        x0=cfg.push_time,
        x1=cfg.push_time + cfg.push_width,
        fillcolor=RED,
        opacity=0.15,
        line_width=0,
        row=1,
        col=1,
    )
    fig.update_xaxes(title_text="t [s]", row=1, col=1)
    fig.update_yaxes(scaleanchor="x2", row=1, col=2)
    fig.update_layout(title="Controller comparison (same actuators, sensors and push)", height=460)
    return fig


def fig_sweep(res: DemoResult, joint: int = 1):
    sel = res.selections[joint]
    s = sweep_ratio(sel.motor, np.linspace(2, 40, 77), requirement=None)
    feas = np.isin(np.round(s.ratio, 6), np.round(sel.sweep.ratio[sel.sweep.feasible], 6))
    fig = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"secondary_y": True}, {}]],
        subplot_titles=(
            "torque (left) & reflected inertia (right) vs ratio",
            "Pareto front (min inertia, max torque density)",
        ),
    )
    fig.add_scatter(
        x=s.ratio, y=s.peak_torque, name="peak torque [N m]", line={"color": BLUE}, row=1, col=1
    )
    fig.add_scatter(
        x=s.ratio,
        y=s.cont_torque,
        name="continuous torque [N m]",
        line={"color": BLUE, "dash": "dash"},
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=s.ratio,
        y=s.reflected_inertia * 1e4,
        name="reflected inertia [kg cm^2]",
        line={"color": RED},
        row=1,
        col=1,
        secondary_y=True,
    )
    fig.add_vline(x=sel.target_ratio, line_dash="dot", row=1, col=1)
    hover = [
        f"N={r:.1f}<br>eta={e:.3f}<br>stages={st}"
        for r, e, st in zip(s.ratio, s.efficiency, s.stages, strict=True)
    ]
    fig.add_scatter(
        x=s.reflected_inertia * 1e4,
        y=s.torque_density,
        mode="markers",
        marker={"color": "#cbd5e1"},
        name="all ratios",
        text=hover,
        hoverinfo="text",
        row=1,
        col=2,
    )
    fig.add_scatter(
        x=s.reflected_inertia[s.pareto] * 1e4,
        y=s.torque_density[s.pareto],
        mode="markers",
        marker={"color": BLUE},
        name="Pareto-optimal",
        text=[h for h, p in zip(hover, s.pareto, strict=True) if p],
        hoverinfo="text",
        row=1,
        col=2,
    )
    fig.add_scatter(
        x=s.reflected_inertia[feas] * 1e4,
        y=s.torque_density[feas],
        mode="markers",
        marker={"color": "rgba(0,0,0,0)", "size": 12, "line": {"color": GREEN, "width": 2}},
        name="meets knee spec",
        row=1,
        col=2,
    )
    k = int(np.argmin(np.abs(s.ratio - sel.target_ratio)))
    fig.add_scatter(
        x=[s.reflected_inertia[k] * 1e4],
        y=[s.torque_density[k]],
        mode="markers",
        marker={"symbol": "star", "size": 18, "color": RED},
        name=f"chosen N={sel.target_ratio:.1f}",
        row=1,
        col=2,
    )
    fig.update_xaxes(title_text="gear ratio N", row=1, col=1)
    fig.update_yaxes(title_text="torque [N m]", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="reflected inertia [kg cm^2]", row=1, col=1, secondary_y=True)
    fig.update_xaxes(title_text="reflected inertia [kg cm^2]", row=1, col=2)
    fig.update_yaxes(title_text="torque density [N m/kg]", row=1, col=2)
    fig.update_layout(
        title=f"Gear-ratio design sweep - {sel.requirement.name} joint, {sel.motor.name}",
        height=480,
    )
    return fig


def fig_cycloid(drive: CycloidalDrive):
    prof = drive.profile() * 1e3
    pitch = drive.pitch_curve() * 1e3
    fig = go.Figure()
    fig.add_scatter(
        x=np.r_[prof[:, 0], prof[0, 0]],
        y=np.r_[prof[:, 1], prof[0, 1]],
        name="disc profile",
        line={"color": BLUE, "width": 2},
        fill="toself",
        fillcolor="rgba(37,99,235,0.08)",
    )
    fig.add_scatter(
        x=np.r_[pitch[:, 0], pitch[0, 0]],
        y=np.r_[pitch[:, 1], pitch[0, 1]],
        name="pitch curve",
        line={"color": "#94a3b8", "dash": "dash", "width": 1},
    )
    R, rr, e = (drive.pin_circle_radius * 1e3, drive.pin_radius * 1e3, drive.eccentricity * 1e3)
    for k in range(drive.n_pins):
        a = 2 * np.pi * k / drive.n_pins
        cx, cy = R * np.cos(a) - e, R * np.sin(a)
        fig.add_shape(
            type="circle", x0=cx - rr, y0=cy - rr, x1=cx + rr, y1=cy + rr, line={"color": RED}
        )
    chk = drive.check()
    fig.update_layout(
        title=(
            f"Cycloidal disc - {drive.n_pins} pins / {drive.n_lobes} lobes, "
            f"i = {drive.ratio:g}:1, k1 = {drive.shortening_coefficient:.2f}, "
            f"checks: {'all pass' if all(chk.values()) else chk}"
        ),
        xaxis={"title": "x [mm]"},
        yaxis={"title": "y [mm]", "scaleanchor": "x"},
        height=560,
    )
    return fig


def fig_estimation(res: DemoResult, joint: int = 1):
    log = res.log
    dt = res.config.dt
    fd = np.gradient(log.q_meas[:, joint], dt)
    m = (log.t > 0.5) & (log.t < 1.2)
    fig = go.Figure()
    fig.add_scatter(x=log.t[m], y=fd[m], name="finite difference", line={"color": "#cbd5e1"})
    fig.add_scatter(x=log.t[m], y=log.qd[m, joint], name="true", line={"color": "black"})
    fig.add_scatter(x=log.t[m], y=log.qd_hat[m, joint], name="Kalman filter", line={"color": BLUE})
    e_kf = np.sqrt(np.mean((log.qd_hat[:, joint] - log.qd[:, joint]) ** 2))
    e_fd = np.sqrt(np.mean((fd - log.qd[:, joint]) ** 2))
    fig.update_layout(
        title=f"Knee velocity estimation - RMS error: KF {e_kf:.3f} vs "
        f"finite-difference {e_fd:.3f} rad/s",
        xaxis={"title": "t [s]"},
        yaxis={"title": "rad/s"},
        height=420,
    )
    return fig


def fig_workspace(res: DemoResult):
    pts, w = workspace_grid(res.chain, 70)
    fig = go.Figure()
    fig.add_scatter(
        x=pts[:, 0],
        y=pts[:, 1],
        mode="markers",
        marker={
            "color": w,
            "colorscale": "Viridis",
            "size": 3,
            "colorbar": {"title": "manipulability"},
        },
        name="reachable points",
    )
    P = joint_positions(res.chain, np.array([-1.9, 1.4]))
    fig.add_scatter(
        x=P[:, 0], y=P[:, 1], mode="lines+markers", line={"color": "black", "width": 6}, name="leg"
    )
    fig.add_scatter(
        x=res.log.x_ref[:, 0], y=res.log.x_ref[:, 1], name="gait path", line={"color": RED}
    )
    fig.update_layout(
        title="Workspace, manipulability and the gait path (stays away from "
        "the straight-knee singularity)",
        xaxis={"title": "x [m]"},
        yaxis={"title": "y [m]", "scaleanchor": "x"},
        height=560,
    )
    return fig


def fig_requirements(res: DemoResult):
    n = len(res.selections)
    fig = make_subplots(rows=1, cols=n, subplot_titles=[s.actuator.label for s in res.selections])
    prof = res.profile
    for j, s in enumerate(res.selections):
        act = s.actuator
        w = np.linspace(0, act.max_speed, 200)
        env = act.output_torque_envelope(w)
        fig.add_scatter(
            x=w,
            y=env,
            name="peak envelope",
            line={"color": BLUE},
            showlegend=j == 0,
            row=1,
            col=j + 1,
        )
        fig.add_scatter(
            x=w,
            y=np.full_like(w, act.continuous_torque),
            name="continuous",
            line={"color": GREEN, "dash": "dash"},
            showlegend=j == 0,
            row=1,
            col=j + 1,
        )
        tau = np.abs(prof.tau[:, j] + act.reflected_inertia * prof.qdd[:, j])
        fig.add_scatter(
            x=np.abs(prof.qd[:, j]),
            y=tau,
            mode="markers",
            marker={"color": RED, "size": 3},
            name="gait demand",
            showlegend=j == 0,
            row=1,
            col=j + 1,
        )
        fig.update_xaxes(
            range=[0, max(3 * np.abs(prof.qd[:, j]).max(), 1)],
            title_text="|speed| [rad/s]",
            row=1,
            col=j + 1,
        )
        fig.update_yaxes(title_text="|torque| [N m]", row=1, col=j + 1)
    fig.update_layout(
        title="Joint demand from inverse dynamics vs. selected actuator envelope", height=440
    )
    return fig


def fig_joint_step():
    act = make_actuator("outrunner-90mm", 9.0, backlash=np.deg2rad(0.5))
    col = simulate_joint(act, reference=step_reference(0.5), t_end=0.6)
    non = simulate_joint(act, reference=step_reference(0.5), t_end=0.6, velocity_feedback="output")
    imp = simulate_joint(
        act,
        mode="impedance",
        kp=40,
        kd=1.0,
        external_torque=impact_torque(15, 0.2, 0.01),
        t_end=0.6,
    )
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "PID step, 0.5° backlash [rad]",
            "transmission torque [N m]",
            "impedance mode: 15 N m impact",
        ),
    )
    fig.add_scatter(
        x=col.t,
        y=col.q_ref,
        name="reference",
        line={"color": "black", "dash": "dash"},
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=col.t, y=col.q, name="motor-velocity D (collocated)", line={"color": BLUE}, row=1, col=1
    )
    fig.add_scatter(
        x=non.t,
        y=non.q,
        name="link-velocity D (non-collocated)",
        line={"color": RED, "width": 1},
        row=1,
        col=1,
    )
    fig.add_scatter(
        x=non.t, y=non.tau_t, showlegend=False, line={"color": RED, "width": 1}, row=1, col=2
    )
    fig.add_scatter(x=col.t, y=col.tau_t, showlegend=False, line={"color": BLUE}, row=1, col=2)
    fig.add_scatter(
        x=imp.t, y=imp.q, name="output angle (impact)", line={"color": GREEN}, row=1, col=3
    )
    fig.add_scatter(
        x=imp.t,
        y=imp.tau_ext / 100,
        name="impact torque / 100",
        line={"color": ORANGE, "width": 1},
        row=1,
        col=3,
    )
    for c in (1, 2, 3):
        fig.update_xaxes(title_text="t [s]", row=1, col=c)
    fig.update_layout(
        title=f"Single actuator ({act.label}) - scipy ODE: why collocated damping matters",
        height=440,
    )
    return fig


def build_site(
    out_dir: str | Path = "public", cfg: DemoConfig | None = None, quick: bool = False
) -> Path:
    _require_plotly()
    out = Path(out_dir)
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    static = resources.files("jointlab.viz") / "static"
    for name in ("index.html", "app.js", "style.css"):
        shutil.copyfile(str(static / name), out / name)

    cfg = cfg or DemoConfig()
    if quick:
        cfg = replace(cfg, t_end=1.0, push_time=0.6)
    results = {c: run_demo(replace(cfg, controller=c)) for c in CONTROLLERS}
    main = results["impedance"]
    figs = {
        "leg_animation": fig_leg_animation(main),
        "time_series": fig_time_series(main),
        "controllers": fig_controller_comparison(results),
        "sweep": fig_sweep(main),
        "cycloid": fig_cycloid(CycloidalDrive()),
        "estimation": fig_estimation(main),
        "workspace": fig_workspace(main),
        "requirements": fig_requirements(main),
        "joint_step": fig_joint_step(),
    }
    for name, fig in figs.items():
        _write(fig, plots / f"{name}.html")

    data = {
        "config": cfg.to_dict(),
        "sizing": [s.report() for s in main.selections],
        "controllers": {c: r.log.summary(0.5) for c, r in results.items()},
        "motors": {
            k: {
                "kt": m.kt,
                "R": m.resistance,
                "J": m.rotor_inertia,
                "V": m.v_bus,
                "i_peak": m.i_peak,
                "mass": m.mass,
            }
            for k, m in MOTOR_LIBRARY.items()
        },
        "plots": list(figs),
    }
    (out / "data.json").write_text(json.dumps(data, indent=2))
    (out / ".nojekyll").write_text("")
    return out
