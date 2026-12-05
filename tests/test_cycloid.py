import numpy as np
import pytest

from jointlab.actuators.cycloidal import CycloidalDrive


def test_ratio_and_lobes():
    d = CycloidalDrive(n_pins=12)
    assert d.ratio == 11 and d.n_lobes == 11 and d.direction == -1


def test_profile_radius_extremes():
    d = CycloidalDrive()
    r = np.hypot(*d.profile(8000).T)
    R, E, rr = d.pin_circle_radius, d.eccentricity, d.pin_radius
    assert r.min() == pytest.approx(R - E - rr, rel=1e-4)
    assert r.max() == pytest.approx(R + E - rr, rel=1e-4)


def test_profile_has_n_minus_1_lobes():
    d = CycloidalDrive(n_pins=10)
    r = np.hypot(*d.profile(6000).T)
    peaks = np.sum((r > np.roll(r, 1)) & (r > np.roll(r, -1)))
    assert peaks == d.n_lobes


def test_pins_touch_profile():
    """Reference pose: every pin (pin circle offset by -E) touches or clears the disc."""
    d = CycloidalDrive()
    prof = d.profile(20000)
    dists = []
    for k in range(d.n_pins):
        a = 2 * np.pi * k / d.n_pins
        c = np.array(
            [d.pin_circle_radius * np.cos(a) - d.eccentricity, d.pin_circle_radius * np.sin(a)]
        )
        dists.append(np.min(np.linalg.norm(prof - c, axis=1)))
    dists = np.array(dists)
    assert np.all(dists >= d.pin_radius - 2e-5)  # no interference
    assert np.sum(np.abs(dists - d.pin_radius) < 2e-5) >= d.n_pins // 2  # many in contact


def test_undercut_detection():
    assert CycloidalDrive().is_valid
    assert not CycloidalDrive(20, 0.04, 0.003, 0.00195).check()["no_undercut"]
    assert not CycloidalDrive(16, 0.04, 0.003, 0.003).check()["shortening_coefficient<1"]


def test_exports(tmp_path):
    d = CycloidalDrive()
    csv = d.to_csv(tmp_path / "p.csv", 500)
    assert np.loadtxt(csv, delimiter=",", skiprows=1).shape == (500, 2)
    dxf = d.to_dxf(tmp_path / "p.dxf", 200).read_text()
    assert dxf.count("\nLINE\n") == 200 and dxf.count("\nCIRCLE\n") == d.n_pins
    assert dxf.strip().endswith("EOF")
