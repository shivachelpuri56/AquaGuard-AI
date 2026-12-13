# 3-minute demo script

**0:00 Introduction (20 s).** "This is AquaGuard AI, a Streamlit app around a model I trained to label water samples potable or non-potable from nine measurements. It is an educational tool, not a lab test."

**0:20 Problem (20 s).** "Safe drinking water needs lab testing. I wanted to see how far nine routine measurements can go with machine learning, and to be honest about where it falls short."

**0:40 Walkthrough (30 s).** Dashboard: dataset size, deployed model, class imbalance chart. Sidebar: five pages.

**1:10 Prediction (60 s).** Open *Water Quality Prediction*.
- Click **Example A** (dataset row 2001, dataset label potable): Predict → model says Potable with a score only slightly above 50%. Point out the guideline table (e.g. trihalomethanes and chloramines above their reference values) and the disclaimer.
- Click **Example B** (row 2988, dataset label non-potable): model says Non-potable; pH 5.8 is flagged outside 6.5–8.5.
- Click **Example C** (pH blank): note the info banner — training median used.
- Show CSV/PDF download, then **Reset**.
Say: "These are real dataset rows, not certified safe or unsafe water."

**2:10 Model comparison (30 s).** *Model Performance*: Random Forest has best accuracy (0.668) but recall 0.309; Logistic Regression has best F1 (0.466) and recall (0.531), so it is deployed. Mention the 0.610 majority baseline.

**2:40 Limitations and conclusion (20 s).** "Performance is modest, scores are uncalibrated, and nine measurements cannot prove safety. The value of the project is the leakage-free pipeline, honest evaluation, and a deployable app. Next: better data, calibration, cross-validation."
