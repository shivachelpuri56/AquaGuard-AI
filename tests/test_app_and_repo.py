import re
from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["Dashboard", "Water Quality Prediction", "Model Performance", "About the Project", "Limitations & Disclaimer"]


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders(page):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception


def test_prediction_flow_and_reset():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value("Water Quality Prediction").run()
    at.button(key="samp0").click().run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert not at.exception and not at.error
    assert any("Model output" in m.value for m in at.markdown)
    next(b for b in at.button if b.label == "Reset").click().run()
    assert "result" not in at.session_state


def test_missing_required_shows_error():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value("Water Quality Prediction").run()
    next(b for b in at.button if b.label == "Predict").click().run()
    assert at.error and "required" in at.error[0].value


def test_no_localhost_or_secrets_in_source():
    for p in list(ROOT.glob("*.py")) + list((ROOT / "aquaguard").glob("*.py")):
        t = p.read_text()
        assert not re.search(r"localhost|127\.0\.0\.1|/home/|C:\\\\", t), p
        assert not re.search(r"(api[_-]?key|secret|password|token)\s*=\s*['\"]", t, re.I), p
    assert not (ROOT / ".streamlit" / "secrets.toml").exists()


def test_deployment_files_and_pins():
    for f in ["app.py", "requirements.txt", "README.md", ".gitignore", "models/water_potability_best_model.joblib",
              "models/model_metadata.json"]:
        assert (ROOT / f).exists(), f
    for l in (ROOT / "requirements.txt").read_text().splitlines():
        assert "==" in l
    assert (ROOT / "models/water_potability_best_model.joblib").stat().st_size < 5_000_000
