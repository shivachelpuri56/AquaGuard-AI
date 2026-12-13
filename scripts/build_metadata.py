"""Re-run the notebook's split/evaluation and write models/model_metadata.json.

Deployed model: the saved Logistic Regression pipeline (NOT retrained here).
Random Forest / Decision Tree are refitted ONLY to recompute confusion matrices
for display; they are not saved or deployed. The script asserts that the
recomputed metrics match the historical notebook metrics to 3 decimals.
"""
import hashlib, json, sys
from datetime import date
from pathlib import Path
import joblib, numpy as np, pandas as pd, sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent.parent
CSV, MODEL = ROOT / "data/water_potability.csv", ROOT / "models/water_potability_best_model.joblib"
HISTORICAL = {  # reported in the project's notebook/report
    "Logistic Regression": dict(Accuracy=0.524, Precision=0.415, Recall=0.531, F1=0.466),
    "Random Forest": dict(Accuracy=0.668, Precision=0.658, Recall=0.309, F1=0.420),
    "Decision Tree": dict(Accuracy=0.648, Precision=0.603, Recall=0.285, F1=0.387)}

df = pd.read_csv(CSV).drop_duplicates().reset_index(drop=True)
X, y = df.drop(columns="Potability"), df["Potability"].astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

imp = lambda: ("imputer", SimpleImputer(strategy="median"))
saved = joblib.load(MODEL)
fits = {"Logistic Regression": saved,
        "Decision Tree": Pipeline([imp(), ("model", DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=42))]),
        "Random Forest": Pipeline([imp(), ("model", RandomForestClassifier(n_estimators=100, max_depth=16, class_weight="balanced", random_state=42, n_jobs=-1))])}
recomputed, cms = {}, {}
for name, m in fits.items():
    if name != "Logistic Regression":
        m.fit(Xtr, ytr)
    p = m.predict(Xte)
    recomputed[name] = dict(Accuracy=accuracy_score(yte, p), Precision=precision_score(yte, p), Recall=recall_score(yte, p), F1=f1_score(yte, p))
    cms[name] = confusion_matrix(yte, p).tolist()  # [[TN, FP], [FN, TP]]
    for k, v in HISTORICAL[name].items():
        assert round(recomputed[name][k], 3) == v, f"{name} {k}: {recomputed[name][k]:.3f} != {v}"

meta = {
    "app_name": "AquaGuard AI — Water Quality Intelligence",
    "model_version": "1.0.0-logreg-balanced",
    "deployed_model": "Logistic Regression (median imputer + StandardScaler + LogisticRegression, class_weight='balanced')",
    "selection_criterion": "Highest test F1-score among the three evaluated models (as in the notebook).",
    "trained_with_sklearn": "1.6.1 (artifact metadata); pinned in requirements.txt",
    "evaluated_on": f"{date.today().isoformat()} (audit re-run), sklearn {sklearn.__version__}",
    "dataset_sha256": hashlib.sha256(CSV.read_bytes()).hexdigest(),
    "dataset": dict(rows=int(len(df)), duplicates_removed=0, class_counts={str(k): int(v) for k, v in y.value_counts().sort_index().items()}),
    "split": dict(test_size=0.2, random_state=42, stratified=True, n_train=len(Xtr), n_test=len(Xte),
                  test_class_counts={str(k): int(v) for k, v in yte.value_counts().sort_index().items()},
                  majority_baseline_accuracy=round(float((yte == 0).mean()), 3)),
    "historical_metrics": HISTORICAL,
    "recomputed_metrics_match_historical": True,
    "confusion_matrices_test": cms,
    "training_medians": {c: float(v) for c, v in zip(X.columns, saved.named_steps["imputer"].statistics_)},
    "feature_ranges": {c: {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())} for c in X.columns},
    "samples": [  # real dataset rows, rounded; labels are DATASET labels, not safety certification
        dict(name="Example A (dataset row 2001)", note="Dataset label: potable (1)", values=dict(ph=6.56, Hardness=164.64, Solids=30660.21, Chloramines=8.85, Sulfate=272.52, Conductivity=533.58, Organic_carbon=10.96, Trihalomethanes=83.66, Turbidity=4.22)),
        dict(name="Example B (dataset row 2988)", note="Dataset label: non-potable (0)", values=dict(ph=5.80, Hardness=201.89, Solids=15327.88, Chloramines=6.86, Sulfate=328.93, Conductivity=281.09, Organic_carbon=19.81, Trihalomethanes=55.40, Turbidity=4.43)),
        dict(name="Example C (dataset row 22, pH missing)", note="Dataset label: non-potable (0); pH left blank", values=dict(ph=None, Hardness=215.98, Solids=17107.22, Chloramines=5.61, Sulfate=326.94, Conductivity=436.26, Organic_carbon=14.19, Trihalomethanes=59.86, Turbidity=5.46))],
}
(ROOT / "models/model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("metadata written; recomputed metrics match historical to 3 dp")
