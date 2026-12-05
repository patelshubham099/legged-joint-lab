"""Simple planetary (epicyclic) gear stage: ratio, assembly constraints, efficiency.

Configuration: ring fixed, sun = input, carrier = output (the usual reducer layout in
quasi-direct-drive leg actuators).

Equations
---------
- Coaxiality (same module):        ``Z_r = Z_s + 2 Z_p``
- Ratio:                           ``i = 1 + Z_r / Z_s``
- Equal-spacing assembly:          ``(Z_s + Z_r) / n_p`` is an integer
- Neighbour (tip clearance):       ``(Z_s + Z_p) sin(pi/n_p) > Z_p + 2``
- Basic (carrier-fixed) efficiency ``eta0 = eta_sp * eta_pr`` from the Niemann loss factor.
- Forward efficiency (Willis):     ``eta = (1 + k eta0) / (1 + k)``, ``k = Z_r/Z_s``
- Back-drive efficiency:           ``eta_b = (1 + k) / (1 + k / eta0)``
- Both are multiplied by ``(1 - other_losses)`` for bearing/seal/churning losses.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from .gear_geometry import contact_ratio, mesh_efficiency


@dataclass(frozen=True)
class PlanetaryStage:
    z_sun: int
    z_planet: int
    z_ring: int
    n_planets: int = 3
    module: float = 0.8e-3  # [m]
    mu: float = 0.06  # tooth sliding friction coefficient
    other_losses: float = 0.01  # bearings, seals, churning (fraction of input power)

    # ---- kinematics -------------------------------------------------------------
    @property
    def ratio(self) -> float:
        return 1.0 + self.z_ring / self.z_sun

    # ---- constraints ------------------------------------------------------------
    def check(self) -> dict[str, bool]:
        """Return each design rule and whether it is satisfied."""
        return {
            "coaxial": self.z_ring == self.z_sun + 2 * self.z_planet,
            "assembly": (self.z_sun + self.z_ring) % self.n_planets == 0,
            "neighbour": (self.z_sun + self.z_planet) * math.sin(math.pi / self.n_planets)
            > self.z_planet + 2,
            "no_undercut": min(self.z_sun, self.z_planet) >= 13,  # ~17 theoretical, 13-14 practical
        }

    @property
    def is_valid(self) -> bool:
        return all(self.check().values())

    # ---- losses -----------------------------------------------------------------
    @property
    def basic_efficiency(self) -> float:
        """Carrier-fixed train efficiency eta0 = eta(sun-planet) * eta(planet-ring)."""
        e_sp = mesh_efficiency(self.z_sun, self.z_planet, self.mu)
        e_pr = mesh_efficiency(self.z_planet, self.z_ring, self.mu, internal=True)
        return e_sp * e_pr

    @property
    def efficiency(self) -> float:
        k = self.z_ring / self.z_sun
        return (1.0 - self.other_losses) * (1.0 + k * self.basic_efficiency) / (1.0 + k)

    @property
    def backdrive_efficiency(self) -> float:
        k = self.z_ring / self.z_sun
        return (1.0 - self.other_losses) * (1.0 + k) / (1.0 + k / self.basic_efficiency)

    # ---- geometry ---------------------------------------------------------------
    @property
    def center_distance(self) -> float:
        return (self.z_sun + self.z_planet) * self.module / 2

    @property
    def ring_pitch_diameter(self) -> float:
        return self.z_ring * self.module

    def contact_ratios(self) -> tuple[float, float]:
        return (
            contact_ratio(self.z_sun, self.z_planet)[0],
            contact_ratio(self.z_planet, self.z_ring, internal=True)[0],
        )

    def sun_tangential_force(self, sun_torque: float, load_sharing: float = 1.15) -> float:
        """Tangential force per sun-planet mesh [N] with a load-sharing factor K_gamma."""
        r_sun = self.z_sun * self.module / 2
        return load_sharing * sun_torque / (self.n_planets * r_sun)


def find_stages(
    target_ratio: float,
    n_planets: int = 3,
    z_sun_range: Iterable[int] = range(12, 41),
    z_planet_range: Iterable[int] = range(12, 61),
    module: float = 0.8e-3,
    max_ring_teeth: int = 120,
    tol: float = 0.05,
) -> list[PlanetaryStage]:
    """All valid single stages within ``tol`` (relative) of ``target_ratio``.

    Sorted by ratio error, then by fewer ring teeth (smaller, lighter stage).
    """
    out: list[PlanetaryStage] = []
    zp_list = list(z_planet_range)
    for zs in z_sun_range:
        for zp in zp_list:
            zr = zs + 2 * zp
            if zr > max_ring_teeth:
                continue
            st = PlanetaryStage(zs, zp, zr, n_planets, module)
            if abs(st.ratio - target_ratio) / target_ratio <= tol and st.is_valid:
                out.append(st)
    out.sort(key=lambda s: (abs(s.ratio - target_ratio), s.z_ring))
    return out


@dataclass(frozen=True)
class PlanetaryGearbox:
    """Series of planetary stages."""

    stages: tuple[PlanetaryStage, ...]

    @property
    def ratio(self) -> float:
        return math.prod(s.ratio for s in self.stages)

    @property
    def efficiency(self) -> float:
        return math.prod(s.efficiency for s in self.stages)

    @property
    def backdrive_efficiency(self) -> float:
        return math.prod(s.backdrive_efficiency for s in self.stages)


def stage_efficiency_estimate(
    stage_ratio: float, z_sun: float = 16.0, mu: float = 0.06, other_losses: float = 0.01
) -> float:
    """Smooth efficiency estimate of an idealised stage of ratio ``stage_ratio``.

    Uses the same Niemann/Willis model as :class:`PlanetaryStage` but with real-valued
    tooth counts (``Z_r = (i - 1) Z_s``), so it varies smoothly with ratio - handy for
    design sweeps before committing to integer tooth counts.
    """
    k = max(stage_ratio - 1.0, 1e-9)
    zr = k * z_sun
    zp = 0.5 * (zr - z_sun)
    if zp < 12.0:  # small ratios: grow the sun so the planet keeps >= 12 teeth
        zp = 12.0
        z_sun = 2 * zp / (k - 1.0) if k > 1.0 else z_sun
        zr = k * z_sun
    eta0 = mesh_efficiency(z_sun, zp, mu) * mesh_efficiency(zp, zr, mu, internal=True)  # type: ignore[arg-type]
    return (1.0 - other_losses) * (1.0 + k * eta0) / (1.0 + k)


def design_gearbox(target_ratio: float, max_stage_ratio: float = 10.0, **kw) -> PlanetaryGearbox:
    """Pick the fewest equal-ratio stages that reach ``target_ratio``, best stage each."""
    n = max(1, math.ceil(math.log(target_ratio) / math.log(max_stage_ratio) - 1e-9))
    per = target_ratio ** (1.0 / n)
    cands = find_stages(per, **kw)
    if not cands:
        raise ValueError(f"no valid planetary stage near ratio {per:.2f}")
    return PlanetaryGearbox(tuple([cands[0]] * n))
