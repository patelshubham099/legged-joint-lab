"""Streamlit app running the real Python models.

Run with ``streamlit run app.py`` (repo root) or ``jointlab app``.
Streamlit is an optional extra: ``pip install 'jointlab[app]'``. Importing this module
does not require Streamlit; :func:`compute` is pure and is what the tests exercise.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from jointlab.actuators.cycloidal import CycloidalDrive
from jointlab.demo import CONTROLLERS, DemoConfig, DemoResult, run_demo


def compute(
    controller: str = "impedance",
    stiffness: float = 1500.0,
    damping: float = 40.0,
    kp: float = 900.0,
    kd: float = 60.0,
    backlash_deg: float = 0.0,
    ratio_override: list[float] | None = None,
    body_mass_share: float = 2.5,
    push: float = 25.0,
    t_end: float = 2.0,
    estimator: str = "kalman",
) -> DemoResult:
    cfg = replace(
        DemoConfig(),
        controller=controller,
        stiffness=stiffness,
        damping=damping,
        kp=kp,
        kd=kd,
        backlash_deg=backlash_deg,
        ratio_override=ratio_override,
        body_mass_share=body_mass_share,
        push_force=[push, 0.0],
        t_end=t_end,
        push_time=min(1.2, 0.6 * t_end),
        estimator=estimator,
    )
    return run_demo(cfg)


def main() -> None:  # pragma: no cover - UI code
    import plotly.graph_objects as go
    import streamlit as st

    from jointlab.viz import web

    st.set_page_config(page_title="Legged Joint Lab", layout="wide", page_icon="🦿")
    st.title("🦿 Legged Joint Lab")
    st.caption(
        "Gear design → actuator sizing → kinematics/dynamics → control → estimation, "
        "running the real Python models."
    )
    with st.sidebar:
        st.header("Controller")
        controller = str(st.selectbox("type", CONTROLLERS))
        stiffness = st.slider("task stiffness K [N/m]", 200, 5000, 1500, 50)
        damping = st.slider("task damping D [N s/m]", 5, 150, 40, 1)
        kp = st.slider("CT / PID kp", 100, 3000, 900, 50)
        kd = st.slider("CT / PID kd", 5, 200, 60, 5)
        estimator = str(st.selectbox("estimator", ["kalman", "finite-difference", "perfect"]))
        st.header("Hardware & task")
        override = st.checkbox("override gear ratios", False)
        ratios = None
        if override:
            r_h = st.slider("hip ratio", 1.0, 40.0, 6.0, 0.5)
            r_k = st.slider("knee ratio", 1.0, 40.0, 12.0, 0.5)
            ratios = [r_h, r_k]
        backlash = st.slider("backlash [deg]", 0.0, 3.0, 0.0, 0.1)
        mass = st.slider("body load per leg [kg]", 0.0, 6.0, 2.5, 0.25)
        push = st.slider("push force [N]", 0.0, 60.0, 25.0, 1.0)
        t_end = st.slider("duration [s]", 1.0, 4.0, 2.0, 0.5)
        run = st.button("Run simulation", type="primary")

    if run or "res" not in st.session_state:
        with st.spinner("simulating (RK4, 5 kHz plant / 1 kHz control)..."):
            st.session_state.res = compute(
                controller,
                stiffness,
                damping,
                kp,
                kd,
                backlash,
                ratios,
                mass,
                push,
                t_end,
                estimator,
            )
    res: DemoResult = st.session_state.res
    s = res.log.summary(0.5)
    c = st.columns(4)
    c[0].metric("RMS tip error", f"{s['rms_tip_error_mm']:.1f} mm")
    c[1].metric("max tip error", f"{s['max_tip_error_mm']:.1f} mm")
    c[2].metric("peak torque hip/knee", " / ".join(f"{v:.1f}" for v in s["peak_joint_torque_Nm"]))
    c[3].metric("peak current", " / ".join(f"{v:.0f} A" for v in s["peak_current_A"]))

    tab = st.tabs(
        [
            "Robot",
            "Signals",
            "Actuator sizing",
            "Gear sweep",
            "Estimation",
            "Cycloidal drive",
            "Workspace",
        ]
    )
    with tab[0]:
        st.plotly_chart(web.fig_leg_animation(res), use_container_width=True)
    with tab[1]:
        st.plotly_chart(web.fig_time_series(res), use_container_width=True)
    with tab[2]:
        st.dataframe([sel.report() for sel in res.selections])
        st.plotly_chart(web.fig_requirements(res), use_container_width=True)
    with tab[3]:
        st.plotly_chart(web.fig_sweep(res), use_container_width=True)
    with tab[4]:
        st.plotly_chart(web.fig_estimation(res), use_container_width=True)
    with tab[5]:
        n = st.slider("pins", 8, 30, 16)
        e = st.slider("eccentricity [mm]", 0.3, 3.0, 1.2, 0.05)
        rr = st.slider("pin radius [mm]", 1.0, 6.0, 3.0, 0.25)
        d = CycloidalDrive(n, 0.040, rr * 1e-3, e * 1e-3)
        st.write(d.check())
        st.plotly_chart(web.fig_cycloid(d), use_container_width=True)
        st.download_button(
            "profile CSV",
            "x_mm,y_mm\n" + "\n".join(f"{x:.5f},{y:.5f}" for x, y in d.profile(1000) * 1e3),
            file_name="cycloid.csv",
        )
    with tab[6]:
        st.plotly_chart(web.fig_workspace(res), use_container_width=True)
    _ = (go, np)


if __name__ == "__main__":  # pragma: no cover - executed by `streamlit run`
    main()
