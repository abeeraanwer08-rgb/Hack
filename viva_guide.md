# Viva Guide — Simple English

## 1. Our solution in 30 seconds
"We predict if a patient comes back to hospital within 30 days. Only 17% do, so we used Macro F1, which treats both
groups equally. We studied the data, built 36 clinical features, and tested models with 5-fold cross-validation.
Our final model mixes CatBoost and LightGBM, trained twice with different random splits. We chose the decision
threshold carefully. Our honest validation Macro F1 is about 0.79, compared with 0.45 for always predicting 'no'."

## 2. Step by step

**Data check.** 9,600 training patients, 2,400 test patients, 25 features. No duplicates. Some values are missing.

**What we found.**
- If a patient has **no follow-up appointment**, the readmission rate doubles (32% vs 14%). So missing data has meaning.
- Vitals are **U-shaped**: very low AND very high blood pressure, temperature and sugar are both dangerous.
- A **very short hospital stay** is risky. The patient may have gone home too early.
- The test set is **winter**: more emergency, breathing and sepsis patients.

**Features we made.**
- Missing flags: "was this value missing?" (made before filling gaps).
- Distance from normal: for example |temperature − 37|. This catches "too low" and "too high" in one number.
- Danger flags (fever, low oxygen, fast heart …) added up into an **instability score**.
- **Shock index** = heart rate ÷ blood pressure.
- Short stay, stay per illness, total past visits, medicine burden, left against medical advice.

**Validation.**
- Stratified 5-fold cross-validation: split the data into 5 parts, train on 4, test on 1, repeat 5 times. Every patient is
  tested once by a model that never saw them. "Stratified" keeps 17% readmissions in every part.
- All models used the same 5 parts, so the comparison is fair.

**Models.**
- Logistic Regression (simple baseline), LightGBM and CatBoost (tree boosting models).
- CatBoost with our features was the best single model (0.789).
- Mixing CatBoost + LightGBM was best (0.792). We repeated it with new random splits and got 0.790, so it is stable.
- Final model = average of 20 models (2 types × 5 folds × 2 seeds).

**Threshold.**
- The model gives a probability. Normally we say "yes" above 0.5, but that is bad for Macro F1 with rare cases.
- We tested many thresholds. F1 was almost the same from 0.26 to 0.385, so we chose the middle: **0.3175**.
  The middle is safer than one lucky peak.

**Results.**
- Honest validation Macro F1: **0.789**. AUC: **0.905**.
- We find about **66%** of readmitted patients; when we say "readmit", we are right about **65%** of the time.
- We flag 459 of 2,400 test patients (19%). That fits the winter rise.

**Explaining the model (SHAP).**
- SHAP shows how much each feature pushes a prediction up or down.
- Our **instability score** was the most important feature in CatBoost. Shock index, temperature deviation and
  "no follow-up × illnesses" were also in the top 8. This proves our clinical features help.

## 3. Likely judge questions and short answers

**Why Macro F1 and not accuracy?**
Only 17% are readmitted. Saying "no" to everyone gives 82% accuracy but is useless. Macro F1 gives both groups equal weight.

**How did you avoid data leakage?**
Features use only that patient's own row, never the answer. Filling and scaling were learned only on training folds.
The test set was never used to choose anything.

**Why is your F1 believable?**
We used "nested" threshold tuning: each fold's threshold was chosen on the other folds. We also re-ran everything
with new random splits and got almost the same score (0.7896 vs 0.7919).

**Why did you not use 0.5 as the threshold?**
Readmissions are rare, so the model's probabilities are low. 0.5 misses many readmissions. 0.32 balances
precision and recall and gave about 0.025 more F1.

**Why mix two models?**
They make different mistakes. Averaging them was better than either one in 4 of 5 folds.

**Did you try stacking?**
Yes. A meta-model scored 0.7907, a little below simple averaging (0.7919). It gave most weight to the same two models,
so we kept the simpler average.

**Why equal weights and not optimized weights?**
Optimized weights can fit noise in the validation data. Equal weights are safer.

**How did you handle missing values?**
We first added "missing" flags because missingness has meaning (no follow-up = high risk). Tree models handle gaps
themselves; for Logistic Regression we filled with the median inside each training fold.

**Did feature engineering help?**
Yes. Logistic Regression went from 0.672 to 0.755. CatBoost improved from 0.780 to 0.789. Our features are among
the top SHAP features.

**What about the noisy feature?**
`portal_registration_mins` had no pattern with readmission. Removing it made no difference, so we kept the feature set simple and unchanged.

**What about the winter shift?**
We checked it in EDA. Our model works similarly on Respiratory (0.79) and Emergency (0.79) patients. It predicts
19% readmissions in test vs 17% in train, which matches a winter rise.

**What are the weaknesses?**
Sepsis patients are harder (0.76). Validation is an estimate, so the real test score may be a bit different.
We had limited time for hyperparameter tuning.

**Is it reproducible?**
Fixed random seeds and fixed folds; Restart session and Run all recreates the submission. *(Say "verified" only if your run gave 459 positives again.)*

**Did you use AI?**
Yes, with organizer permission, for code writing, debugging and suggestions. We ran every step, checked all outputs and
made the decisions. It is disclosed in the notebook and report.

## 4. Key numbers to remember
| What | Number |
|---|---|
| Train / test patients | 9,600 / 2,400 |
| Readmission rate (train) | 17.3% |
| New features | 36 (61 total) |
| Best single model | CatBoost + features, 0.789 |
| Final honest Macro F1 | 0.789 |
| AUC | 0.905 |
| Threshold | 0.3175 |
| Test flagged | 459 (19.1%) |
| All-zero baseline | 0.449 |
