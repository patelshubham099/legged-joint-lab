"""Command-line interface: ``jointlab <command>`` (alias ``actuator-design``)."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import __version__


def _cmd_size(args) -> int:
    from .demo import DemoConfig, make_gait
    from .robot.model import two_link_leg
    from .robot.sizing import size_leg_actuators

    cfg = DemoConfig.from_toml(args.config) if args.config else DemoConfig()
    _, sels = size_leg_actuators(two_link_leg(), make_gait(cfg), margin=cfg.sizing_margin)
    print(json.dumps([s.report() for s in sels], indent=2))
    return 0


def _cmd_sweep(args) -> int:
    from .actuators.motor import MOTOR_LIBRARY
    from .actuators.sweep import JointRequirement, sweep_ratio

    motor = MOTOR_LIBRARY[args.motor]
    req = JointRequirement(args.torque, args.speed, args.rms_torque)
    res = sweep_ratio(
        motor,
        np.linspace(args.min_ratio, args.max_ratio, args.n),
        link_inertia=args.link_inertia,
        requirement=req,
    )
    print(
        f"motor: {motor.name}   requirement: {args.torque} N m peak, {args.speed} rad/s, "
        f"{args.rms_torque} N m RMS"
    )
    print(
        f"{'N':>6} {'stg':>3} {'eta':>6} {'J_r[kg m2]':>11} {'T_pk':>7} {'w0':>7} "
        f"{'mass':>5} feas pareto"
    )
    for row in res.as_rows():
        print(
            f"{row['ratio']:6.2f} {row['stages']:3d} {row['efficiency']:6.3f} "
            f"{row['reflected_inertia']:11.3e} {row['peak_torque']:7.2f} "
            f"{row['max_speed']:7.1f} {row['mass']:5.2f} {'  Y ' if row['feasible'] else '  - '}"
            f" {'  *' if row['pareto'] else ''}"
        )
    print(f"recommended ratio: {res.best_ratio}")
    if args.plot:
        from .viz.plots import plot_sweep

        plot_sweep(res, args.plot)
        print(f"saved {args.plot}")
    return 0


def _cmd_simulate(args) -> int:
    from .demo import DemoConfig, run_demo

    cfg = DemoConfig.from_toml(args.config) if args.config else DemoConfig()
    if args.controller:
        cfg = replace(cfg, controller=args.controller)
    if args.t_end:
        cfg = replace(cfg, t_end=args.t_end)
    res = run_demo(cfg)
    print("actuators:", ", ".join(a.label for a in res.actuators))
    print(json.dumps(res.log.summary(0.5), indent=2))
    out = Path(args.out)
    if args.plots:
        from .viz.plots import plot_estimation, plot_tracking

        plot_tracking(res.log, out / f"tracking_{cfg.controller}.png")
        plot_estimation(res.log, cfg.dt, out / f"estimation_{cfg.controller}.png")
        print(f"plots saved to {out}/")
    if args.gif:
        from .viz.animate import animate_log

        p = animate_log(
            res.chain,
            res.log,
            out / f"leg_{cfg.controller}.gif",
            t_max=min(cfg.t_end, 2.5),
            ground_y=cfg.ground_y,
        )
        print(f"animation saved to {p}")
    return 0


def _cmd_cycloid(args) -> int:
    from .actuators.cycloidal import CycloidalDrive

    d = CycloidalDrive(args.pins, args.R * 1e-3, args.pin_radius * 1e-3, args.e * 1e-3)
    print(
        f"ratio {d.ratio:g}:1 (output reversed), k1 = {d.shortening_coefficient:.3f}, "
        f"min convex radius = {d.min_convex_curvature_radius() * 1e3:.2f} mm"
    )
    print("checks:", d.check())
    if args.csv:
        print("wrote", d.to_csv(args.csv))
    if args.dxf:
        print("wrote", d.to_dxf(args.dxf))
    if args.plot:
        from .viz.plots import plot_cycloid

        plot_cycloid(d, args.plot)
        print("wrote", args.plot)
    return 0 if d.is_valid else 2


def _cmd_planetary(args) -> int:
    from .actuators.planetary import find_stages

    for st in find_stages(args.ratio, n_planets=args.planets, tol=args.tol)[: args.top]:
        print(
            f"Zs={st.z_sun:3d} Zp={st.z_planet:3d} Zr={st.z_ring:3d}  i={st.ratio:7.3f}  "
            f"eta={st.efficiency:.4f}  eta_back={st.backdrive_efficiency:.4f}  "
            f"eps_sp/eps_pr={st.contact_ratios()[0]:.2f}/{st.contact_ratios()[1]:.2f}"
        )
    return 0


def _cmd_site(args) -> int:
    from .viz.web import build_site

    out = build_site(args.out, quick=args.quick)
    print(f"static dashboard written to {out}/ (open {out}/index.html)")
    return 0


def _cmd_app(args) -> int:  # pragma: no cover - launches a server
    import subprocess
    import sys

    from .ui import streamlit_app

    return subprocess.call([sys.executable, "-m", "streamlit", "run", streamlit_app.__file__])


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jointlab", description=__doc__)
    p.add_argument("--version", action="version", version=f"jointlab {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("size", help="size hip/knee actuators from the gait dynamics")
    s.add_argument("--config", help="TOML config (see configs/leg_demo.toml)")
    s.set_defaults(func=_cmd_size)

    s = sub.add_parser("sweep", help="gear-ratio design sweep for one joint")
    s.add_argument("--motor", default="outrunner-90mm")
    s.add_argument("--torque", type=float, default=15.0, help="peak torque [N m]")
    s.add_argument("--speed", type=float, default=15.0, help="peak speed [rad/s]")
    s.add_argument("--rms-torque", type=float, default=6.0)
    s.add_argument("--link-inertia", type=float, default=0.02)
    s.add_argument("--min-ratio", type=float, default=2)
    s.add_argument("--max-ratio", type=float, default=30)
    s.add_argument("--n", type=int, default=29)
    s.add_argument("--plot", help="save a PNG")
    s.set_defaults(func=_cmd_sweep)

    s = sub.add_parser("simulate", help="closed-loop leg simulation")
    s.add_argument("--config")
    s.add_argument("--controller", choices=["impedance", "computed-torque", "pid"])
    s.add_argument("--t-end", type=float)
    s.add_argument("--out", default="outputs")
    s.add_argument("--plots", action="store_true")
    s.add_argument("--gif", action="store_true")
    s.set_defaults(func=_cmd_simulate)

    s = sub.add_parser("cycloid-profile", help="generate/check a cycloidal disc profile")
    s.add_argument("--pins", type=int, default=16)
    s.add_argument("--R", type=float, default=40.0, help="pin circle radius [mm]")
    s.add_argument("--pin-radius", type=float, default=3.0, help="[mm]")
    s.add_argument("--e", type=float, default=1.2, help="eccentricity [mm]")
    s.add_argument("--csv")
    s.add_argument("--dxf")
    s.add_argument("--plot")
    s.set_defaults(func=_cmd_cycloid)

    s = sub.add_parser("planetary", help="list valid planetary tooth counts for a ratio")
    s.add_argument("ratio", type=float)
    s.add_argument("--planets", type=int, default=3)
    s.add_argument("--tol", type=float, default=0.03)
    s.add_argument("--top", type=int, default=10)
    s.set_defaults(func=_cmd_planetary)

    s = sub.add_parser("build-site", help="build the static web dashboard")
    s.add_argument("--out", default="public")
    s.add_argument("--quick", action="store_true", help="shorter simulations")
    s.set_defaults(func=_cmd_site)

    s = sub.add_parser("app", help="launch the Streamlit app (pip install 'jointlab[app]')")
    s.set_defaults(func=_cmd_app)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
