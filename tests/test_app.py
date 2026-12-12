"""Smoke test for the Streamlit demo: every tab renders and a retrained model matches the stored scores."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
DATA = Path(__file__).resolve().parents[1] / "data" / "train.csv"


@pytest.mark.skipif(not DATA.exists(), reason="data/train.csv not present")
def test_app_renders_and_reproduces():
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any(m.label.startswith("Recall on unseen Fuzzers") for m in at.metric)
    at.selectbox(key="lab_model").set_value("Logistic Regression")
    at.button(key="lab_retrain").click()
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("0.00e+00" in s.value for s in at.success), [s.value for s in at.success]
