"""Model loading, input validation and prediction for AquaGuard AI.

The saved artifact is a complete scikit-learn Pipeline (median imputer ->
standard scaler -> logistic regression). Preprocessing is *never* refitted
here: the training-set medians/means stored inside the pipeline are used.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "water_potability_best_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"

# Column names/order exactly as the pipeline was fitted (note lowercase "ph").
FEATURES = ["ph", "Hardness", "Solids", "Chloramines", "Sulfate",
            "Conductivity", "Organic_carbon", "Trihalomethanes", "Turbidity"]
# Columns that contain missing values in the training data; may be left blank
# and are then imputed with the training median stored in the pipeline.
OPTIONAL = {"ph", "Sulfate", "Trihalomethanes"}
LABELS = {0: "Non-potable", 1: "Potable"}


class ValidationError(ValueError):
    """Raised when user input cannot be sent to the model."""


@lru_cache(maxsize=1)
def load_model():
    pipe = joblib.load(MODEL_PATH)
    got = list(getattr(pipe, "feature_names_in_", []))
    if got != FEATURES:
        raise RuntimeError(f"Model expects features {got}, app uses {FEATURES}")
    return pipe


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def validate_inputs(raw: dict) -> tuple[dict, list[str]]:
    """Return (clean values with None for blanks, warnings). Raise ValidationError."""
    unknown = set(raw) - set(FEATURES)
    if unknown:
        raise ValidationError(f"Unknown parameter(s): {', '.join(sorted(unknown))}")
    ranges = load_metadata()["feature_ranges"]
    clean, errors, warnings = {}, [], []
    for f in FEATURES:
        v = raw.get(f)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            if f in OPTIONAL:
                clean[f] = None
            else:
                errors.append(f"{f} is required.")
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            errors.append(f"{f} must be a number.")
            continue
        v = float(v)
        if not math.isfinite(v):
            errors.append(f"{f} must be a finite number.")
        elif v < 0:
            errors.append(f"{f} cannot be negative.")
        elif f == "ph" and v > 14:
            errors.append("ph must be between 0 and 14.")
        else:
            clean[f] = v
            lo, hi = ranges[f]["min"], ranges[f]["max"]
            if v < lo or v > hi:
                warnings.append(f"{f} = {v:g} is outside the range seen in the training data "
                                f"({lo:g}–{hi:g}); the model is extrapolating.")
    if errors:
        raise ValidationError(" ".join(errors))
    return clean, warnings


def predict(raw: dict) -> dict:
    clean, warnings = validate_inputs(raw)
    pipe = load_model()
    row = pd.DataFrame([clean], columns=FEATURES).astype(float)  # None -> NaN
    cls = int(pipe.predict(row)[0])
    proba = pipe.predict_proba(row)[0]
    classes = [int(c) for c in pipe.classes_]
    return {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "inputs": clean,
        "imputed": [f for f in FEATURES if clean[f] is None],
        "predicted_class": cls,
        "label": LABELS[cls],
        "probabilities": {LABELS[c]: float(p) for c, p in zip(classes, proba)},
        "warnings": warnings,
        "model_version": load_metadata()["model_version"],
    }
