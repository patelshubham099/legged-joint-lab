"""Kinematics, Jacobian/singularity analysis and rigid-body dynamics of the leg and a 3-DOF arm.

Run: python examples/03_kinematics_dynamics.py [output_dir]
"""

import sys
from pathlib import Path

import numpy as np

from jointlab.robot import dynamics as dyn
from jointlab.robot import kinematics as kin
from jointlab.robot.model import three_link_arm, two_link_leg
from jointlab.viz.plots import plot_workspace

out = Path(sys.argv[1] if len(sys.argv) > 1 else "docs/images")
leg, arm = two_link_leg(), three_link_arm()

q = np.array([-1.9, 1.4])
x = kin.fk(leg, q)
print("leg FK", x.round(4), " analytic IK ->", kin.ik_analytic(leg, x[:2]).round(4))
qn, ok, it = kin.ik_numeric(leg, x[:2], q0=np.array([-1.5, 0.5]))
print(f"numeric DLS IK -> {qn.round(4)} (converged={ok} in {it} iterations)")
print(
    "manipulability",
    round(kin.manipulability(leg, q), 5),
    " cond(J)",
    round(kin.condition_number(leg, q), 2),
)
print("straight knee singular?", kin.is_singular(leg, np.array([-1.5, 0.0])))

pose = np.array([0.35, 0.2, 0.3])
qa = kin.ik_analytic(arm, pose)
print("\n3-DOF arm IK for pose", pose, "->", qa.round(4), " FK check", kin.fk(arm, qa).round(4))

qd = np.array([1.0, -2.0, 0.5])
print("M(q) =\n", dyn.mass_matrix(arm, qa).round(4))
print("C(q,qd) qd + g(q) =", dyn.bias_forces(arm, qa, qd).round(4))
print("RNEA tau for qdd = [1, 0, 0]:", dyn.rnea(arm, qa, qd, np.array([1.0, 0, 0])).round(4))
plot_workspace(leg, out / "workspace.png")
print("saved", out / "workspace.png")
