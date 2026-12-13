# Viva questions and answers

Key numbers: 3,276 samples; test n=656 (400 non-potable / 256 potable); LR acc 0.524, P 0.415, R 0.531, F1 0.466; RF 0.668 / 0.658 / 0.309 / 0.420; DT 0.648 / 0.603 / 0.285 / 0.387; majority baseline 0.610.

## A. 40 core questions
**Dataset**
1. *What is the dataset?* 3,276 water samples, 9 numeric features, binary Potability label (1,998 non-potable, 1,278 potable).
2. *Which features have missing values?* pH (491), Sulfate (781), Trihalomethanes (162).
3. *Is it balanced?* No, ~61% non-potable / 39% potable.
4. *Why a stratified split?* It keeps the class ratio equal in train and test, giving stable evaluation.
5. *Why random_state=42?* Reproducibility: same split every run.

**Preprocessing**
6. *How were missing values handled?* Median imputation, fitted on training data only.
7. *Why median, not mean?* It is robust to outliers and skew.
8. *Why scale features?* Logistic regression is regularised and gradient-based; unscaled large features (Solids ~20,000) dominate.
9. *Why no scaling for trees?* Splits depend on feature order, not magnitude.
10. *Why use a Pipeline?* It bundles preprocessing and model, preventing leakage and train/serve mismatch.

**Models**
11. *How does Logistic Regression work?* It models the log-odds of the positive class as a linear function of features, passed through a sigmoid.
12. *What does class_weight="balanced" do?* Reweights errors inversely to class frequency, increasing minority-class recall and shifting probabilities.
13. *How does a Decision Tree work?* Recursive splits that reduce impurity (Gini); easy to interpret but prone to overfit.
14. *How does Random Forest work?* Many decorrelated trees on bootstrap samples with random feature subsets; predictions are averaged/voted.
15. *Why is RF usually better than DT?* Averaging reduces variance.

**Metrics**
16. *Define accuracy.* Correct predictions ÷ all predictions.
17. *Precision?* TP ÷ (TP+FP): how many "potable" outputs were right.
18. *Recall?* TP ÷ (TP+FN): how many potable-labelled samples were found.
19. *F1?* Harmonic mean of precision and recall.
20. *Which metric matters here?* Recall/precision for the potable class matter more than accuracy, given imbalance and the cost of false "potable" outputs.
21. *What is the confusion matrix for the deployed model?* TN 208, FP 192, FN 120, TP 136.

**Fit and leakage**
22. *Overfitting?* Fitting training noise; high train, low test performance.
23. *Underfitting?* Model too simple to capture signal; poor on both.
24. *Is LR over- or underfitting?* Likely underfitting: linear model, accuracy below baseline.
25. *What is data leakage?* Test information influencing training, e.g. fitting an imputer on all data.
26. *How did you avoid it?* Split first; imputer/scaler fitted inside pipelines on training data only.

**Engineering**
27. *Why Streamlit?* Python-only, quick interactive apps, free Community Cloud hosting.
28. *Why joblib?* Efficient serialisation of scikit-learn objects with NumPy arrays.
29. *Risk of pickled models?* Version mismatch and arbitrary-code execution if untrusted; so pin scikit-learn 1.6.1 and only load your own file.
30. *Why save the whole pipeline?* So inference applies the same imputation/scaling learnt in training.
31. *How is input validated?* Numeric, finite, non-negative, pH 0–14; required fields enforced; out-of-range values warn.
32. *What happens with blank pH?* The stored training median is used; the app tells the user.
33. *How is the app deployed?* Push to GitHub, create the app on Streamlit Community Cloud pointing to `app.py`.
34. *Why pin dependencies?* Reproducible builds and compatibility with the pickled model.

**Limitations and scope**
35. *Main limitation?* Weak signal: accuracy 0.524, F1 0.466.
36. *Can this certify water?* No; potability depends on microbiological and chemical tests beyond these nine features.
37. *Are probabilities reliable?* No; they are uncalibrated and class-weight-shifted.
38. *Real-world safety concerns?* False "potable" outputs could cause illness; hence disclaimers and guideline context.
39. *Future scope?* Better data, calibration, cross-validation, gradient boosting, SHAP explanations.
40. *Privacy?* No personal data collected; nothing stored.

## B. 10 difficult questions
1. *Accuracy 0.524 is below the 0.610 baseline. Why deploy it?* Under F1/recall it is the best of three, but it is not a good model; the app says so. Honest answer: none is adequate.
2. *Isn't selecting the model on the test set leakage?* Mild selection bias: the chosen model's score is optimistic. Fix: nested CV or a separate validation set.
3. *Why does balancing hurt accuracy?* It trades majority-class correctness for minority recall.
4. *RF accuracy is higher; why isn't it deployed?* Its recall is 0.309: it misses ~69% of potable samples; the criterion was F1.
5. *Could threshold tuning help?* Yes: choose the threshold on validation data from the precision-recall curve for a desired trade-off.
6. *How would you calibrate probabilities?* Platt scaling or isotonic regression via cross-validation, then check reliability curves.
7. *Median imputation vs. model-based imputation?* Medians shrink variance and ignore correlations; iterative or KNN imputation might help, tested inside CV.
8. *Why might the features carry little signal?* The dataset's labels may not follow real standards, and key contaminants are absent.
9. *How do you verify the saved model equals the notebook?* Reproduce metrics on the same split and compare coefficients (done: equal).
10. *What happens for out-of-range inputs?* Logistic regression extrapolates linearly; the app warns rather than trusting the output.

## C. Why performance is not high (5)
1. *Is low performance a bug?* No; it reproduces exactly, so it reflects the data and model.
2. *Is a linear model too simple?* Possibly, but RF/DT also have low recall, suggesting limited signal rather than model capacity alone.
3. *Does imbalance explain it?* It explains why accuracy misleads and recall is low, not the weak signal entirely.
4. *Does missing data explain it?* It contributes noise (≈25% missing sulfate), but imputation is unlikely to be the sole cause.
5. *What would you try next?* Cross-validated tuning, gradient boosting, feature engineering, and, above all, better-documented data.

## D. Choosing the final model (5)
1. *Criterion?* Highest test F1, as in the notebook.
2. *Why not accuracy?* Imbalance makes it uninformative (baseline 0.610).
3. *Is the F1 gap meaningful?* 0.466 vs 0.420 on 656 samples; with one split and no confidence interval, it is suggestive, not conclusive.
4. *What if false "potable" outputs are costlier?* Prefer precision; Random Forest has higher precision (0.658) but would still need review.
5. *How would you finalise rigorously?* Repeated stratified CV, a held-out final test set, and a pre-stated metric.

## E. Real-world applicability (5)
1. *Can it replace lab tests?* No.
2. *Which regulations apply?* WHO guidelines, national rules such as US EPA or the EU directive; compliance is shown by lab results.
3. *Who could be harmed by errors?* Consumers relying on a wrong "potable" output.
4. *Would it generalise to other regions?* Unknown: provenance and sampling are unclear.
5. *What deployment safeguards exist?* Prominent disclaimers, uncalibrated-score notice, guideline comparison, input validation, no data storage.
