# AquaGuard AI — Water Quality Intelligence

A Streamlit app that wraps an existing, saved scikit-learn model to classify the **dataset's Potability label** from nine water measurements.
Educational project (VOIS AICTE Batch 2, 2026–2027).

> \\\*\\\*Disclaimer:\\\*\\\* Outputs are \\\*not\\\* laboratory results or safety certification. The model is weak (see below). Use certified lab testing for any real drinking-water decision.

## Overview and problem statement

Given pH, hardness, solids, chloramines, sulfate, conductivity, organic carbon, trihalomethanes and turbidity, predict whether a sample is labelled potable (1) or non-potable (0) in the Water Potability dataset, and place the inputs next to published guideline values.

## Features

Dashboard · Prediction form with units, tooltips and validation · optional blank pH/sulfate/THM (training-median imputation) · out-of-range warnings · demo samples (real dataset rows) · gauge, class scores, guideline comparison chart · CSV and PDF export · Model Performance page · About · Limitations. No data is stored.

## Dataset

`data/water\\\_potability.csv`: 3,276 rows, 9 features + `Potability` (0 = non-potable: 1,998; 1 = potable: 1,278). Missing: pH 491, Sulfate 781, Trihalomethanes 162. No duplicate rows. Widely distributed on Kaggle ("Water Quality", Aditya Kadiwal); check the Kaggle page for current licence/attribution.

## Model methodology

Notebook: `notebooks/Water\\\_Quality\\\_Prediction\\\_FAST.ipynb`. Stratified 80/20 split (`random\\\_state=42`, n\_test=656: 400 class 0 / 256 class 1). Pipelines fit on training data only (no leakage): median imputer → (StandardScaler for LR) → classifier, all with `class\\\_weight="balanced"`.

**Deployed model:** the *saved* Logistic Regression pipeline (`models/water\\\_potability\\\_best\\\_model.joblib`), chosen as highest test F1 among three models. It was **not retrained**. The artifact was saved with scikit-learn 1.6.1, which is therefore pinned.

## Evaluation (historical notebook results, reproduced exactly during audit)

|Model|Accuracy|Precision|Recall|F1|
|-|-|-|-|-|
|Logistic Regression (deployed)|0.524|0.415|0.531|0.466|
|Random Forest|0.668|0.658|0.309|0.420|
|Decision Tree|0.648|0.603|0.285|0.387|

Majority-class baseline accuracy on the test set: 0.610 — higher than the deployed model's accuracy. Confusion matrices in the app were recomputed during the audit by re-running the notebook split (`scripts/build\\\_metadata.py`); RF/DT were refitted only for that purpose and are not saved or deployed.

## Architecture

```
water\\\_potability.csv ──► notebook (split, fit, evaluate) ──► joblib Pipeline \\\[imputer → scaler → LogReg]
                                                               │
scripts/build\\\_metadata.py ──► models/model\\\_metadata.json ──────┤
                                                               ▼
user input ─► aquaguard/inference.py (validate, order, predict) ─► app.py (Streamlit) ─► CSV/PDF (in memory)
```

## Project structure

```
app.py  requirements.txt  README.md  .gitignore  .streamlit/config.toml
aquaguard/{inference,guidelines,report}.py   models/{\\\*.joblib,model\\\_metadata.json}
data/water\\\_potability.csv   notebooks/   scripts/build\\\_metadata.py   tests/   docs/{DEMO\\\_SCRIPT,VIVA\\\_QA}.md
```

## Install and run locally

```bash
python -m venv .venv \\\&\\\& source .venv/bin/activate   # Windows: .venv\\\\Scripts\\\\activate
pip install -r requirements.txt
streamlit run app.py
python -m pytest -q          # run tests
python scripts/build\\\_metadata.py   # optional: re-verify metrics and regenerate metadata
```

Python 3.12 was used for verification (3.11–3.13 should work).

## Deploy to Streamlit Community Cloud (manual steps)

1. Create a GitHub repo and push this folder (`.venv` is git-ignored): `git init \\\&\\\& git add . \\\&\\\& git commit -m "AquaGuard AI" \\\&\\\& git branch -M main \\\&\\\& git remote add origin <URL> \\\&\\\& git push -u origin main`.
2. Sign in at share.streamlit.io with GitHub → **Create app** → pick the repo, branch `main`, main file `app.py`.
3. In **Advanced settings** choose Python 3.12. Click **Deploy**.
4. Open the live URL and walk through all five pages and one prediction. Only then consider it deployed.

Deployment checklist: \[ ] repo pushed · \[ ] `app.py` selected · \[ ] Python 3.12 · \[ ] no secrets needed · \[ ] app loads · \[ ] sample prediction works · \[ ] CSV/PDF download works.

## Screenshots

*Placeholders:* `docs/screenshots/dashboard.png`, `prediction.png`, `performance.png`.

## Limitations

Weak model; class imbalance; nine measurements cannot establish potability (no microbiology, metals, etc.); unclear dataset provenance; uncalibrated scores; imputed values add uncertainty; guideline values are context and vary by jurisdiction.

## Ethical considerations

No personal data collected; nothing stored; wording avoids implying water is safe; a false "potable" output could cause harm, so the app repeats the disclaimer wherever a result is shown.

## Guideline sources

WHO *Guidelines for Drinking-water Quality*; US EPA drinking-water regulations; EU Directive (EU) 2020/2184. Numeric reference values in `aquaguard/guidelines.py` were entered from these sources and should be re-verified against current editions.

## Future improvements

Better features/data with documented provenance, probability calibration, cross-validation and threshold tuning, gradient boosting, per-parameter explanations (SHAP), multilingual UI.



\## Dataset and Attribution



This project uses the Water Potability dataset published by Aditya Kadiwal on Kaggle.



Dataset: https://www.kaggle.com/datasets/adityakadiwal/water-potability



The dataset contains water quality parameters used to classify samples as potable (1) or non-potable (0).



The dataset is used for academic and educational machine learning experimentation.



Attribution: Aditya Kadiwal, Water Potability Dataset, Kaggle.

