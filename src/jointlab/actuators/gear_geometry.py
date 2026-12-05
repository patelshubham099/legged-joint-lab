"""Involute spur-gear geometry helpers (standard full-depth teeth, no profile shift)."""

from __future__ import annotations

import math

DEFAULT_PRESSURE_ANGLE = math.radians(20.0)


def contact_ratio(
    z1: int,
    z2: int,
    module: float = 1.0,
    pressure_angle: float = DEFAULT_PRESSURE_ANGLE,
    internal: bool = False,
    addendum_coeff: float = 1.0,
) -> tuple[float, float, float]:
    """Transverse contact ratio of a spur pair.

    Returns ``(eps_alpha, eps_1, eps_2)`` where ``eps_1``/``eps_2`` are the addendum
    (approach/recess) contact ratios of pinion and wheel, ``eps_alpha = eps_1 + eps_2``.
    ``z1`` is the pinion (external); ``z2`` is the wheel, internal when ``internal``.
    """
    m, a = module, pressure_angle
    ha = addendum_coeff * m
    r1, r2 = z1 * m / 2, z2 * m / 2
    rb1, rb2 = r1 * math.cos(a), r2 * math.cos(a)
    ra1 = r1 + ha
    pb = math.pi * m * math.cos(a)
    g1 = math.sqrt(ra1**2 - rb1**2) - r1 * math.sin(a)
    if internal:
        ra2 = r2 - ha  # internal gear tip circle is inside the pitch circle
        g2 = r2 * math.sin(a) - math.sqrt(max(ra2**2 - rb2**2, 0.0))
    else:
        ra2 = r2 + ha
        g2 = math.sqrt(ra2**2 - rb2**2) - r2 * math.sin(a)
    e1, e2 = g1 / pb, g2 / pb
    return e1 + e2, e1, e2


def mesh_loss_factor(z1: int, z2: int, internal: bool = False) -> float:
    """Niemann/Ohlendorf gear loss factor ``H_V`` for a spur mesh.

    ``H_V = pi * (1/z1 +/- 1/z2) * (1 - eps_a + eps_1^2 + eps_2^2)``
    (``-`` for an internal mesh). Mesh power loss = ``mu * H_V * P_in``.
    """
    ea, e1, e2 = contact_ratio(z1, z2, internal=internal)
    sign = -1.0 if internal else 1.0
    return math.pi * (1.0 / z1 + sign / z2) * (1.0 - ea + e1**2 + e2**2)


def mesh_efficiency(z1: int, z2: int, mu: float = 0.06, internal: bool = False) -> float:
    """Single-mesh efficiency ``eta = 1 - mu * H_V`` (sliding friction only)."""
    return 1.0 - mu * mesh_loss_factor(z1, z2, internal=internal)
