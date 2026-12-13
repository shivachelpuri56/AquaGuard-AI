import math
import pandas as pd
import pytest
from aquaguard import report
from aquaguard.inference import FEATURES, LABELS, ValidationError, load_metadata, load_model, predict, validate_inputs

OK = dict(ph=7.0, Hardness=190.0, Solids=20000.0, Chloramines=7.0, Sulfate=330.0, Conductivity=420.0,
          Organic_carbon=14.0, Trihalomethanes=66.0, Turbidity=4.0)


def test_model_loads_and_is_pipeline():
    m = load_model()
    assert [n for n, _ in m.steps] == ["imputer", "scaler", "model"]


def test_feature_order_matches_model():
    assert list(load_model().feature_names_in_) == FEATURES


def test_valid_prediction_and_label_mapping():
    r = predict(OK)
    assert r["predicted_class"] in (0, 1) and r["label"] == LABELS[r["predicted_class"]]


def test_probabilities_valid():
    p = predict(OK)["probabilities"]
    assert set(p) == {"Non-potable", "Potable"} and math.isclose(sum(p.values()), 1.0, abs_tol=1e-9)
    assert all(0 <= v <= 1 for v in p.values())


def test_missing_optional_values_use_training_median():
    blank = {**OK, "ph": None, "Sulfate": None, "Trihalomethanes": None}
    med = load_metadata()["training_medians"]
    filled = {**OK, "ph": med["ph"], "Sulfate": med["Sulfate"], "Trihalomethanes": med["Trihalomethanes"]}
    a, b = predict(blank), predict(filled)
    assert a["imputed"] == ["ph", "Sulfate", "Trihalomethanes"]
    assert a["probabilities"]["Potable"] == pytest.approx(b["probabilities"]["Potable"], abs=1e-9)


@pytest.mark.parametrize("bad", [{"Hardness": None}, {"Hardness": -1}, {"ph": 15}, {"Solids": "abc"},
                                 {"Turbidity": float("inf")}, {"bogus": 1}])
def test_invalid_input_rejected(bad):
    with pytest.raises(ValidationError):
        predict({**OK, **bad})


def test_out_of_range_warns_but_predicts():
    r = predict({**OK, "Solids": 90000.0})
    assert any("Solids" in w for w in r["warnings"])


def test_pipeline_matches_notebook_metrics():
    """Saved pipeline reproduces the historical LR test metrics on the notebook's split."""
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split
    from aquaguard.inference import ROOT
    df = pd.read_csv(ROOT / "data" / "water_potability.csv").drop_duplicates()
    X, y = df.drop(columns="Potability"), df["Potability"].astype(int)
    _, Xte, _, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    p = load_model().predict(Xte)
    assert round(accuracy_score(yte, p), 3) == 0.524 and round(f1_score(yte, p), 3) == 0.466


def test_downloads():
    r = predict(OK)
    csv = report.result_to_csv(r).decode()
    assert "predicted_label" in csv and "Turbidity" in csv
    assert report.result_to_pdf(r)[:4] == b"%PDF"
