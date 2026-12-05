"""Planar serial-chain robot model (revolute joints, vertical x-y plane, gravity -y).

Joint angles are relative; absolute link angle ``theta_i = sum_{j<=i} q_j`` measured
from the +x axis. Each link has length ``l``, mass ``m``, centre of mass at distance
``r`` along the link and inertia ``I`` about its COM (z axis).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Link:
    length: float
    mass: float
    com: float
    inertia: float
    name: str = ""


@dataclass(frozen=True)
class PlanarChain:
    links: tuple[Link, ...]
    gravity: float = 9.81
    base: tuple[float, float] = (0.0, 0.0)
    q_min: tuple[float, ...] = field(default_factory=tuple)
    q_max: tuple[float, ...] = field(default_factory=tuple)
    name: str = "planar-chain"

    @property
    def n(self) -> int:
        return len(self.links)

    @property
    def lengths(self) -> np.ndarray:
        return np.array([lk.length for lk in self.links])

    @property
    def reach(self) -> float:
        return float(self.lengths.sum())

    def within_limits(self, q: np.ndarray) -> bool:
        if not self.q_min:
            return True
        return bool(np.all(q >= np.array(self.q_min)) and np.all(q <= np.array(self.q_max)))


def two_link_leg(scale: float = 1.0) -> PlanarChain:
    """Hip-knee leg on a fixed-hip test stand, roughly small-quadruped sized.

    Hip at the origin; the leg hangs straight down at ``q = (-pi/2, 0)``. Joint limits
    keep the knee on one side (``q2 > 0``) so the analytic IK branch is unique.
    """
    thigh = Link(0.22 * scale, 0.9, 0.08 * scale, 0.0060, "thigh")
    shank = Link(0.22 * scale, 0.25, 0.10 * scale, 0.0015, "shank")
    return PlanarChain(
        (thigh, shank),
        base=(0.0, 0.0),
        q_min=(-np.pi, 0.05),
        q_max=(0.0, np.pi - 0.05),
        name="2-DOF leg",
    )


def three_link_arm() -> PlanarChain:
    links = (
        Link(0.30, 1.2, 0.15, 0.010, "upper"),
        Link(0.25, 0.8, 0.12, 0.005, "fore"),
        Link(0.10, 0.3, 0.05, 0.0005, "wrist"),
    )
    return PlanarChain(links, name="3-DOF planar arm")


def link_inertia_about_joint(link: Link) -> float:
    return link.inertia + link.mass * link.com**2
