import math

import numpy as np
import pytest

from jointlab.actuators.gear_geometry import contact_ratio, mesh_efficiency
from jointlab.actuators.gear_strength import (
    MATERIALS,
    elasticity_factor,
    lewis_form_factor,
    min_face_width,
    rate_spur_pair,
)
from jointlab.actuators.harmonic import HarmonicDrive
from jointlab.actuators.motor import MOTOR_LIBRARY
from jointlab.actuators.planetary import PlanetaryStage, design_gearbox, find_stages


def test_motor_envelope_and_thermal():
    m = MOTOR_LIBRARY["outrunner-90mm"]
    assert m.max_torque(0.0) == pytest.approx(m.peak_torque)
    assert m.max_torque(m.no_load_speed) == pytest.approx(0.0, abs=1e-9)
    w = np.linspace(0, m.no_load_speed, 50)
    assert np.all(np.diff(m.max_torque(w)) <= 1e-12)  # monotonically non-increasing
    lo, hi = m.current_limits(0.0)
    assert lo == -m.i_peak and hi == m.i_peak
    # thermal: steady state = T_amb + I^2 R R_th
    T = 25.0
    for _ in range(20000):
        T = m.thermal_step(T, 10.0, 0.1)
    assert T == pytest.approx(25.0 + 100 * m.resistance * m.r_th, rel=1e-3)


def test_planetary_ratio_and_constraints():
    st = PlanetaryStage(18, 27, 72, 3)
    assert st.ratio == pytest.approx(5.0)
    assert st.is_valid
    bad = PlanetaryStage(18, 27, 73, 3)
    assert not bad.check()["coaxial"]
    assert not PlanetaryStage(20, 25, 70, 4).check()["assembly"]  # 90/4 not integer


def test_planetary_efficiency_bounds():
    st = PlanetaryStage(18, 27, 72, 3)
    assert 0.9 < st.basic_efficiency < 1.0
    # a planetary passes most power through the carrier: eta > eta0
    assert st.basic_efficiency < st.efficiency / (1 - st.other_losses) < 1.0
    assert 0.0 < st.backdrive_efficiency <= st.efficiency
    lossless = PlanetaryStage(18, 27, 72, 3, mu=0.0, other_losses=0.0)
    assert lossless.efficiency == pytest.approx(1.0)


def test_find_stages_all_valid():
    for target in (4.0, 6.0, 9.0):
        cands = find_stages(target, tol=0.02)
        assert cands, target
        for st in cands:
            assert st.is_valid
            assert abs(st.ratio - target) / target <= 0.02
    gb = design_gearbox(36.0)
    assert len(gb.stages) == 2
    assert gb.ratio == pytest.approx(36.0, rel=0.08)


def test_contact_ratio_textbook():
    # 20 deg standard spur: z=20/40 has eps_alpha ~ 1.64 (Shigley-type value)
    ea, e1, e2 = contact_ratio(20, 40)
    assert ea == pytest.approx(1.64, abs=0.03)
    assert e1 + e2 == pytest.approx(ea)
    # internal gear meshes have higher contact ratio than external with same tooth counts
    assert contact_ratio(20, 80, internal=True)[0] > contact_ratio(20, 80)[0]
    assert 0.97 < mesh_efficiency(20, 40) < 1.0


def test_gear_strength_scaling():
    assert lewis_form_factor(20) == pytest.approx(0.322)
    assert math.sqrt(1e-6) * elasticity_factor(
        MATERIALS["case-hardened-steel"], MATERIALS["case-hardened-steel"]
    ) == pytest.approx(189.8, rel=0.01)
    r1 = rate_spur_pair(5.0, 18, 36, 1e-3, 0.010)
    r2 = rate_spur_pair(10.0, 18, 36, 1e-3, 0.010)
    assert r2.sigma_f == pytest.approx(2 * r1.sigma_f)  # bending linear in load
    assert r2.sigma_h == pytest.approx(math.sqrt(2) * r1.sigma_h)  # Hertz ~ sqrt(load)
    b = min_face_width(5.0, 18, 36, 1e-3)
    r = rate_spur_pair(5.0, 18, 36, 1e-3, b)
    assert r.safety_bending >= 1.4 - 1e-6 and r.safety_contact >= 1.0 - 1e-6


def test_harmonic_drive():
    hd = HarmonicDrive()
    assert hd.ratio == pytest.approx(50.0)
    assert hd.windup(hd.t1) == pytest.approx(hd.t1 / hd.k1)
    assert hd.windup(-10.0) == pytest.approx(-hd.windup(10.0))
    # secant stiffness rises with load (stiffening curve)
    assert hd.secant_stiffness(40) > hd.secant_stiffness(5)
