"""GIF animation of a planar leg/arm simulation (Pillow writer, headless)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from ..robot.model import PlanarChain  # noqa: E402
from ..robot.simulation import SimLog, leg_points_over_time  # noqa: E402


def animate_log(
    chain: PlanarChain,
    log: SimLog,
    path: str | Path,
    fps: int = 25,
    t_max: float | None = None,
    ground_y: float | None = None,
) -> Path:
    dt = log.t[1] - log.t[0]
    stride = max(1, int(round(1.0 / (fps * dt))))
    idx = np.arange(0, len(log.t), stride)
    if t_max is not None:
        idx = idx[log.t[idx] <= t_max]
    P = leg_points_over_time(chain, log.q[idx])
    fig, ax = plt.subplots(figsize=(4.2, 4.2), dpi=80)
    r = chain.reach * 1.1
    ax.set_xlim(-r * 0.75, r * 0.75)
    ax.set_ylim(-r, r * 0.35)
    ax.set_aspect("equal")
    ax.axis("off")
    if ground_y is not None:
        ax.axhline(ground_y, color="#475569", lw=2)
        ax.fill_between([-r, r], ground_y - 0.1, ground_y, color="#e2e8f0")
    ax.plot(log.x_ref[:, 0], log.x_ref[:, 1], "--", color="#94a3b8", lw=1)
    ax.plot([0], [0], "s", color="#0f172a", ms=10)
    (leg,) = ax.plot([], [], "o-", color="#2563eb", lw=5, ms=8, mfc="#0f172a")
    (trail,) = ax.plot([], [], color="#f97316", lw=1.2)
    arrow = ax.annotate(
        "", xy=(0, 0), xytext=(0, 0), arrowprops={"arrowstyle": "->", "color": "#dc2626", "lw": 2}
    )
    txt = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=8)

    def update(k):
        i = idx[k]
        leg.set_data(P[k, :, 0], P[k, :, 1])
        j0 = max(0, k - 12)
        trail.set_data(P[j0 : k + 1, -1, 0], P[j0 : k + 1, -1, 1])
        f = log.f_contact[i] + log.f_dist[i]
        tip = P[k, -1]
        arrow.set_position(tip)
        arrow.xy = tuple(tip + 0.002 * f)
        push = " PUSH!" if np.linalg.norm(log.f_dist[i]) > 0 else ""
        txt.set_text(f"t = {log.t[i]:.2f} s  {log.meta.get('controller', '')}{push}")
        return leg, trail, arrow, txt

    anim = FuncAnimation(fig, update, frames=len(idx), blit=False)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    anim.save(p, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return p
