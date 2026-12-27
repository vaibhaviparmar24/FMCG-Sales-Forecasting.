"""Phase 16: the Streamlit dashboard runs end to end on the saved outputs without exceptions."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_runs():
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py"), default_timeout=240).run()
    assert not at.exception
    assert len(at.tabs) == 8
