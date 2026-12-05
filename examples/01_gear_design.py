"""Reducer design: planetary tooth counts, gear strength, cycloidal profile, harmonic stiffness.

Run: python examples/01_gear_design.py [output_dir]
"""

import sys
from pathlib import Path

from jointlab.actuators import CycloidalDrive, HarmonicDrive, find_stages, rate_spur_pair
from jointlab.viz.plots import plot_cycloid

out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")

print("Planetary stages near 6:1 (ring fixed, sun in, carrier out):")
for st in find_stages(6.0, tol=0.02)[:5]:
    eps = st.contact_ratios()
    print(
        f"  Zs/Zp/Zr = {st.z_sun}/{st.z_planet}/{st.z_ring}  i = {st.ratio:.3f}  "
        f"eta = {st.efficiency:.4f}  eps_sp = {eps[0]:.2f}  eps_pr = {eps[1]:.2f}"
    )

st = find_stages(6.0, tol=0.02)[0]
torque_per_mesh = st.sun_tangential_force(4.0) * st.z_sun * st.module / 2
r = rate_spur_pair(torque_per_mesh, st.z_sun, st.z_planet, st.module, 8e-3, speed_pinion=300.0)
print(
    f"\nSun-planet mesh at 4 N m sun torque, b = 8 mm: sigma_F = {r.sigma_f / 1e6:.0f} MPa "
    f"(S_F = {r.safety_bending:.2f}), sigma_H = {r.sigma_h / 1e6:.0f} MPa "
    f"(S_H = {r.safety_contact:.2f}), K_v = {r.k_v:.3f}"
)

cyc = CycloidalDrive()
print(f"\nCycloidal drive {cyc.n_pins} pins -> {cyc.ratio:g}:1, checks {cyc.check()}")
cyc.to_csv(out.parent / "cad" / "cycloid_disc.csv")
cyc.to_dxf(out.parent / "cad" / "cycloid_disc.dxf")
plot_cycloid(cyc, out / "cycloid_profile.png")

hd = HarmonicDrive()
print(
    f"\nHarmonic drive {hd.ratio:g}:1, wind-up at 20 N m = {hd.windup(20.0) * 1e3:.2f} mrad, "
    f"secant stiffness {hd.secant_stiffness(20.0):.0f} N m/rad"
)
print(f"\nsaved {out / 'cycloid_profile.png'} and CAD files in {out.parent / 'cad'}")
