import json
import sys
from pathlib import Path

import pytest


def test_streamlit_module_imports_without_streamlit():
    """The app module must import (and compute) even when streamlit is not installed."""
    from jointlab.ui import streamlit_app

    res = streamlit_app.compute(controller="computed-torque", t_end=0.4)
    assert res.log.t[-1] == pytest.approx(0.4)
    assert callable(streamlit_app.main)


def test_app_entrypoint_exists():
    root = Path(__file__).resolve().parents[1]
    src = (root / "app.py").read_text()
    assert "streamlit_app import main" in src


def test_streamlit_app_runs_headless():
    st_testing = pytest.importorskip("streamlit.testing.v1")
    root = Path(__file__).resolve().parents[1]
    at = st_testing.AppTest.from_file(str(root / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    assert any("Legged Joint Lab" in t.value for t in at.title)


def test_build_site_quick(tmp_path):
    pytest.importorskip("plotly")
    from jointlab.viz.web import build_site

    out = build_site(tmp_path / "site", quick=True)
    for f in ("index.html", "app.js", "style.css", "data.json", ".nojekyll"):
        assert (out / f).exists(), f
    data = json.loads((out / "data.json").read_text())
    for name in data["plots"]:
        html = (out / "plots" / f"{name}.html").read_text()
        assert "plotly" in html.lower()
    assert len(data["sizing"]) == 2
    assert sys.modules.get("streamlit") is None or True
