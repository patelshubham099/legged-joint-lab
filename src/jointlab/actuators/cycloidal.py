"""Cycloidal drive: ratio, disc profile generation, undercut check and CAD export.

Geometry (single disc, ``N`` ring pins, ``N-1`` lobes):

- ``R``   pin-circle radius
- ``Rr``  pin (roller) radius
- ``E``   eccentricity of the input cam

Disc profile (widely used closed form, parameter ``t in [0, 2 pi)``)::

    psi = atan2( sin((1-N) t),  R/(E N) - cos((1-N) t) )
    x =  R cos t - Rr cos(t + psi) - E cos(N t)
    y = -R sin t + Rr sin(t + psi) + E sin(N t)

With ``Rr = 0`` this is the epitrochoidal *pitch curve* traced by the pin centres
relative to the disc; the real profile is its inward offset by ``Rr``.

Design checks
-------------
- Shortening coefficient ``k1 = E N / R < 1`` (otherwise the pitch curve loops).
- No undercut: ``Rr < rho_min``, the minimum radius of curvature of the pitch curve on
  its convex (lobe) portions; otherwise the offset curve forms cusps/loops.

Reduction (ring pins fixed, eccentric = input, disc = output): ``i = N - 1``, with the
output rotating opposite to the input.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CycloidalDrive:
    n_pins: int = 16
    pin_circle_radius: float = 0.040  # R [m]
    pin_radius: float = 0.003  # Rr [m]
    eccentricity: float = 0.0012  # E [m]

    @property
    def n_lobes(self) -> int:
        return self.n_pins - 1

    @property
    def ratio(self) -> float:
        return float(self.n_pins - 1)

    @property
    def direction(self) -> int:
        """Output rotation sense relative to input (-1 = reversed)."""
        return -1

    @property
    def shortening_coefficient(self) -> float:
        return self.eccentricity * self.n_pins / self.pin_circle_radius

    def profile(self, n_points: int = 2000, pin_radius: float | None = None) -> np.ndarray:
        """Disc profile as an ``(n_points, 2)`` array (closed curve, last != first)."""
        R, E, N = self.pin_circle_radius, self.eccentricity, self.n_pins
        rr = self.pin_radius if pin_radius is None else pin_radius
        t = np.linspace(0.0, 2 * np.pi, n_points, endpoint=False)
        psi = np.arctan2(np.sin((1 - N) * t), R / (E * N) - np.cos((1 - N) * t))
        x = R * np.cos(t) - rr * np.cos(t + psi) - E * np.cos(N * t)
        y = -R * np.sin(t) + rr * np.sin(t + psi) + E * np.sin(N * t)
        return np.column_stack([x, y])

    def pitch_curve(self, n_points: int = 4000) -> np.ndarray:
        return self.profile(n_points, pin_radius=0.0)

    def pitch_curvature_radius(self, n_points: int = 8000) -> np.ndarray:
        """Signed radius of curvature of the pitch curve (analytic derivatives).

        Sign is normalised so that convex (lobe-tip) portions are positive.
        """
        R, E, N = self.pin_circle_radius, self.eccentricity, self.n_pins
        t = np.linspace(0.0, 2 * np.pi, n_points, endpoint=False)
        dx = -R * np.sin(t) + E * N * np.sin(N * t)
        dy = -R * np.cos(t) + E * N * np.cos(N * t)
        ddx = -R * np.cos(t) + E * N**2 * np.cos(N * t)
        ddy = R * np.sin(t) - E * N**2 * np.sin(N * t)
        kappa = (dx * ddy - dy * ddx) / (dx**2 + dy**2) ** 1.5
        # orientation from the signed (shoelace) area: convex portions turn the same way
        x = R * np.cos(t) - E * np.cos(N * t)
        y = -R * np.sin(t) + E * np.sin(N * t)
        area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
        kappa *= np.sign(area)
        with np.errstate(divide="ignore"):
            return 1.0 / kappa

    def min_convex_curvature_radius(self) -> float:
        rho = self.pitch_curvature_radius()
        convex = rho[np.isfinite(rho) & (rho > 0)]
        return float(convex.min()) if convex.size else 0.0

    def check(self) -> dict[str, bool]:
        return {
            "shortening_coefficient<1": self.shortening_coefficient < 1.0,
            "no_undercut": bool(self.pin_radius < self.min_convex_curvature_radius()),
            "pins_do_not_overlap": bool(
                2 * self.pin_radius < 2 * self.pin_circle_radius * np.sin(np.pi / self.n_pins)
            ),
        }

    @property
    def is_valid(self) -> bool:
        return all(self.check().values())

    # ---- export -------------------------------------------------------------------
    def to_csv(self, path: str | Path, n_points: int = 2000) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        pts = self.profile(n_points) * 1000.0
        np.savetxt(p, pts, delimiter=",", header="x_mm,y_mm", comments="", fmt="%.6f")
        return p

    def to_dxf(self, path: str | Path, n_points: int = 2000) -> Path:
        """Minimal ASCII DXF (R12, LINE entities, millimetres) - opens in any CAD tool."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        pts = self.profile(n_points) * 1000.0
        closed = np.vstack([pts, pts[:1]])
        lines = ["0", "SECTION", "2", "ENTITIES"]
        for (x1, y1), (x2, y2) in zip(closed[:-1], closed[1:], strict=True):
            lines += [
                "0",
                "LINE",
                "8",
                "CYCLOID",
                "10",
                f"{x1:.6f}",
                "20",
                f"{y1:.6f}",
                "30",
                "0.0",
                "11",
                f"{x2:.6f}",
                "21",
                f"{y2:.6f}",
                "31",
                "0.0",
            ]
        # pin circles for reference
        R, rr = self.pin_circle_radius * 1000, self.pin_radius * 1000
        e = self.eccentricity * 1000
        for k in range(self.n_pins):
            a = 2 * np.pi * k / self.n_pins
            lines += [
                "0",
                "CIRCLE",
                "8",
                "PINS",
                "10",
                f"{R * np.cos(a) - e:.6f}",
                "20",
                f"{R * np.sin(a):.6f}",
                "30",
                "0.0",
                "40",
                f"{rr:.6f}",
            ]
        lines += ["0", "ENDSEC", "0", "EOF"]
        p.write_text("\n".join(lines) + "\n")
        return p
