"""Simplified spur-gear rating: tooth-root bending and flank contact stress.

This follows the *structure* of ISO 6336 (method B/C style factors) but with
simplified factor choices, intended for early design-space screening, not
certification. Stated assumptions:

- Standard 20 deg full-depth involute teeth, no profile shift, spur (beta = 0).
- Bending: Lewis form factor ``Y`` (tabulated, load at tip) with stress-correction
  folded in, ``sigma_F = F_t K_A K_v K_Fb / (b m Y)``.
- Contact (ISO 6336-2 basic form):
  ``sigma_H = Z_H Z_E Z_eps sqrt(F_t/(b d1) (u +/- 1)/u) sqrt(K_A K_v K_Hb)``
  with ``Z_H = sqrt(2 / (sin a cos a))``, ``Z_eps = sqrt((4 - eps_a)/3)``.
- Dynamic factor (Barth, cut teeth): ``K_v = (6.1 + v) / 6.1``.
- Safety factors: ``S_F = sigma_FP/sigma_F`` with ``sigma_FP = 2 sigma_Flim`` (Y_ST = 2,
  life factors = 1) and ``S_H = sigma_Hlim / sigma_H``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .gear_geometry import DEFAULT_PRESSURE_ANGLE, contact_ratio

# Lewis form factor Y for 20 deg full-depth teeth (Shigley, Table 14-2).
_LEWIS_Z = np.array(
    [
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        24,
        26,
        28,
        30,
        34,
        38,
        43,
        50,
        60,
        75,
        100,
        150,
        300,
        400,
    ]
)
_LEWIS_Y = np.array(
    [
        0.245,
        0.261,
        0.277,
        0.290,
        0.296,
        0.303,
        0.309,
        0.314,
        0.322,
        0.328,
        0.331,
        0.337,
        0.346,
        0.353,
        0.359,
        0.371,
        0.384,
        0.397,
        0.409,
        0.422,
        0.435,
        0.447,
        0.460,
        0.472,
        0.480,
    ]
)


def lewis_form_factor(z: int) -> float:
    if z < 12:
        raise ValueError("Lewis table starts at 12 teeth")
    return float(np.interp(z, _LEWIS_Z, _LEWIS_Y))


@dataclass(frozen=True)
class GearMaterial:
    name: str
    sigma_hlim: float  # contact endurance limit [Pa]
    sigma_flim: float  # nominal bending endurance limit [Pa]
    youngs_modulus: float = 206e9
    poisson: float = 0.3


# Indicative values in the ranges of ISO 6336-5 quality-grade MQ charts.
MATERIALS = {
    "case-hardened-steel": GearMaterial("case-hardened-steel", 1500e6, 500e6),
    "through-hardened-steel": GearMaterial("through-hardened-steel", 750e6, 300e6),
    "nitrided-steel": GearMaterial("nitrided-steel", 1200e6, 420e6),
}


@dataclass(frozen=True)
class SpurPairRating:
    sigma_f: float
    sigma_h: float
    safety_bending: float
    safety_contact: float
    tangential_force: float
    k_v: float
    contact_ratio: float


def elasticity_factor(m1: GearMaterial, m2: GearMaterial) -> float:
    """Z_E [sqrt(Pa)]; ~189.8 sqrt(MPa) for steel/steel."""
    return math.sqrt(
        1.0
        / (
            math.pi
            * ((1 - m1.poisson**2) / m1.youngs_modulus + (1 - m2.poisson**2) / m2.youngs_modulus)
        )
    )


def rate_spur_pair(
    torque_pinion: float,
    z1: int,
    z2: int,
    module: float,
    face_width: float,
    speed_pinion: float = 0.0,
    material: GearMaterial = MATERIALS["case-hardened-steel"],
    internal: bool = False,
    k_a: float = 1.25,
    k_beta: float = 1.15,
    pressure_angle: float = DEFAULT_PRESSURE_ANGLE,
) -> SpurPairRating:
    """Rate a spur pair. ``torque_pinion`` [N m] on the pinion (z1); speed in rad/s."""
    d1 = z1 * module
    ft = 2.0 * torque_pinion / d1
    v = abs(speed_pinion) * d1 / 2
    k_v = (6.1 + v) / 6.1
    y = lewis_form_factor(z1)
    sigma_f = ft * k_a * k_v * k_beta / (face_width * module * y)

    eps_a = contact_ratio(z1, z2, module, pressure_angle, internal)[0]
    z_h = math.sqrt(2.0 / (math.sin(pressure_angle) * math.cos(pressure_angle)))
    z_e = elasticity_factor(material, material)
    z_eps = math.sqrt((4.0 - eps_a) / 3.0)
    u = z2 / z1
    upm = (u - 1.0) if internal else (u + 1.0)
    sigma_h = (
        z_h
        * z_e
        * z_eps
        * math.sqrt(ft / (face_width * d1) * upm / u)
        * math.sqrt(k_a * k_v * k_beta)
    )
    return SpurPairRating(
        sigma_f=sigma_f,
        sigma_h=sigma_h,
        safety_bending=2.0 * material.sigma_flim / sigma_f,
        safety_contact=material.sigma_hlim / sigma_h,
        tangential_force=ft,
        k_v=k_v,
        contact_ratio=eps_a,
    )


def min_face_width(
    torque_pinion: float,
    z1: int,
    z2: int,
    module: float,
    s_f_min: float = 1.4,
    s_h_min: float = 1.0,
    **kw,
) -> float:
    """Smallest face width [m] meeting both safety targets (bisection, both monotonic)."""

    def ok(b: float) -> bool:
        r = rate_spur_pair(torque_pinion, z1, z2, module, b, **kw)
        return r.safety_bending >= s_f_min and r.safety_contact >= s_h_min

    lo, hi = 1e-4, 1.0
    if not ok(hi):
        raise ValueError("no face width up to 1 m satisfies the safety targets")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi
