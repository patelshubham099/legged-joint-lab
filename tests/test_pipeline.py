import json
from dataclasses import replace

import numpy as np
import pytest

from jointlab.cli import main
from jointlab.demo import DemoConfig, run_demo
from jointlab.robot.dynamics import rnea
from jointlab.robot.sizing import gait_task_profile, size_leg_actuators
from jointlab.robot.trajectory import SteppingGait


def test_task_profile_matches_inverse_dynamics(leg):
    g = SteppingGait()
    prof = gait_task_profile(leg, g, n_per_cycle=100)
    k = 10
    np.testing.assert_allclose(
        prof.tau[k], rnea(leg, prof.q[k], prof.qd[k], prof.qdd[k], prof.f_contact[k])
    )


def test_sizing_meets_requirement(leg):
    prof, sels = size_leg_actuators(leg, SteppingGait())
    assert [s.requirement.name for s in sels] == ["hip", "knee"]
    for j, s in enumerate(sels):
        act = s.actuator
        tau = prof.tau[:, j] + act.reflected_inertia * prof.qdd[:, j]
        env = act.output_torque_envelope(np.abs(prof.qd[:, j]))
        assert np.all(np.abs(tau) <= env)
        assert np.sqrt(np.mean(tau**2)) <= act.continuous_torque
        assert all(st.is_valid for st in s.gearbox.stages)
        assert s.sun_rating["S_F_sun"] >= 1.4 and s.sun_rating["S_H_sun"] >= 1.0
    # heavier stance load -> bigger demand
    _, sels2 = size_leg_actuators(leg, SteppingGait(body_mass_share=5.0))
    assert sels2[1].requirement.peak_torque > sels[1].requirement.peak_torque


@pytest.fixture(scope="module")
def short_demo():
    cfg = replace(DemoConfig(), t_end=1.2, push_time=0.8)
    return run_demo(cfg)


def test_end_to_end_demo_tracks_and_rejects_push(short_demo):
    log = short_demo.log
    assert np.all(np.isfinite(log.q))
    assert log.rms_tracking_error(0.3) < 0.01  # < 10 mm RMS on a moving gait
    after = log.t > 1.1
    assert log.tracking_error[after].max() < 0.02  # recovered after the push
    assert (log.f_contact[:, 1] > 1).any()  # it actually touched the ground


def test_config_toml_roundtrip(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[control]\ncontroller = "pid"\nkp = 500.0\n[sim]\nt_end = 0.5\n')
    cfg = DemoConfig.from_toml(p)
    assert cfg.controller == "pid" and cfg.kp == 500.0 and cfg.t_end == 0.5
    with pytest.raises(ValueError):
        DemoConfig.from_dict({"nope": 1})


def test_cli_commands(tmp_path, capsys):
    assert main(["planetary", "6", "--top", "2"]) == 0
    assert main(["cycloid-profile", "--csv", str(tmp_path / "c.csv")]) == 0
    assert main(["sweep", "--n", "5"]) == 0
    assert main(["size"]) == 0
    out = capsys.readouterr().out
    assert "recommended ratio" in out and '"joint": "knee"' in out


def test_cli_simulate(tmp_path, capsys):
    cfg = tmp_path / "c.toml"
    cfg.write_text("[sim]\nt_end = 0.4\npush_time = 0.2\n")
    assert main(["simulate", "--config", str(cfg), "--out", str(tmp_path), "--plots"]) == 0
    assert (tmp_path / "tracking_impedance.png").exists()
    txt = capsys.readouterr().out
    summary = json.loads(txt[txt.index("{") : txt.rindex("}") + 1])
    assert summary["rms_tip_error_mm"] < 20
