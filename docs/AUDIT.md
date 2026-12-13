# Project audit summary

**Files received:** `water_potability.csv`, `water_potability_best_model.joblib`, `Water_Quality_Prediction_FAST.ipynb`. No separate report, requirements file or other artifacts were supplied.

| Check | Finding |
|---|---|
| Dataset | 3,276 × 10, no duplicates; missing pH 491, Sulfate 781, THM 162; classes 1,998 / 1,278. Matches your description. |
| Saved model | `sklearn.pipeline.Pipeline`: median imputer → StandardScaler → LogisticRegression(balanced, max_iter=1000). Only Logistic Regression was saved; RF/DT were not. |
| Reusable? | Yes. Loads with no warnings under scikit-learn 1.6.1 (version it was saved with). Newer versions emit `InconsistentVersionWarning`, so 1.6.1 is pinned. |
| Feature order | `ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity`. The column is lowercase `ph`; the app uses the model's own names and a test checks this. |
| Reproducibility | Re-running the notebook's split (80/20, stratified, seed 42) reproduced all 12 historical metrics to 3 decimals, and the saved LR coefficients equal a fresh fit. The notebook has no stored outputs, so this re-run is the evidence. |
| Selection criterion | Notebook sorts by test F1 → Logistic Regression. Not assumed: confirmed in code. |
| Leakage | Imputer/scaler live inside pipelines fitted on training data only: no preprocessing leakage. Minor caveat: the model is *selected* on the same test set it is reported on, so its score is slightly optimistic; cross-validation would be cleaner. |
| Labels | 0 = non-potable, 1 = potable; consistent with model `classes_`. |
| Notebook issues | Depends on `google.colab` (upload/download); the sample prediction uses invented values; no cross-validation or calibration. |
| Missing for an app | Inference module, validation, UI, tests, requirements, README, deployment config — all created. Original files preserved unchanged (notebook copied to `notebooks/`). |
| Weak result | Deployed accuracy 0.524 < majority baseline 0.610. This is stated in the app. |
