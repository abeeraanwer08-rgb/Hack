# CarePulse 30-Day Readmission — Technical Summary Report
**Capital Youth Expo 2026 · Competition 06 · AI (Main Event)**

## 1. Problem
Binary classification of `readmitted_30d` for 2,400 Q4 winter-surge discharges, trained on 9,600 Q1–Q3 discharges
(17.29% readmitted). 25 features: 19 numeric (vitals, labs, utilization, discharge logistics) and 6 categorical.
Metric: Macro F1. Predicting all zeros scores 0.4493.

## 2. Data audit (EDA)
- No duplicate IDs, no duplicate rows, no train–test ID overlap; test row order matches the sample submission.
- Seven numeric columns have missing values (3%–28%), with similar rates in train and test.
- **Informative missingness:** a missing follow-up appointment gives a 32.1% readmission rate vs 14.4% when scheduled.
- **Non-monotonic (U-shaped) risk** for systolic BP, temperature, glucose and HbA1c; high-only risk for heart rate,
  creatinine and CRP; **short length of stay** is high-risk (premature discharge).
- `portal_registration_mins` is flat against the target (noisy telemetry); weekday is weak.
- **Seasonal shift:** test has more Emergency (52% vs 47%), Respiratory (20% vs 16%) and Sepsis (10.5% vs 7.9%) cases.

## 3. Feature engineering (36 features, 61 total)
All features are row-wise and target-free (no leakage), applied identically to train and test.
- Missingness flags for 7 columns plus a missing count (created before any imputation).
- Deviation from clinical normal: |SBP−120|, |HR−75|, |Temp−37|, |Glucose−110|, |HbA1c−5.7|, 100−SpO₂.
- 10 abnormal-vital flags (hypotension, hypertension, tachycardia, fever, hypothermia, hypoxia, hypo/hyperglycaemia,
  renal impairment, high CRP) summed into an **instability score**.
- Shock index (HR/SBP); short stay (<2 days), short stay × instability, stay per comorbidity.
- Total prior visits, recent discharge (≤30 days), medication burden, age × comorbidity, charges per day,
  against-medical-advice flag, no-follow-up × comorbidity.

## 4. Validation strategy
- Stratified 5-fold CV (seed 42); identical folds for every model.
- Preprocessing for Logistic Regression (median imputation, scaling, one-hot) fitted inside each training fold.
- Threshold tuned on out-of-fold (OOF) probabilities. To avoid optimistic scores, the main comparison metric is a
  **nested-threshold F1**: each fold's threshold is chosen using only the other four folds.
- Robustness: the selected blend was re-run on new folds and new model seeds (2026).

## 5. Models and results (nested Macro F1, same folds)
| Model | Features | AUC | Nested F1 |
|---|---|---|---|
| Logistic Regression | raw 25 | 0.764 | 0.6722 |
| Logistic Regression | engineered 61 | 0.871 | 0.7548 |
| LightGBM | raw 25 | 0.899 | 0.7852 |
| LightGBM | engineered 61 | 0.898 | 0.7821 |
| LightGBM | engineered minus noisy features | 0.899 | 0.7824 |
| CatBoost | raw 25 | 0.899 | 0.7799 |
| CatBoost | engineered 61 | 0.901 | 0.7889 |
| Stacking (LR meta-model, 5 models) | — | 0.903 | 0.7907 |
| **Blend: CatBoost (eng.) + LightGBM (raw)** | — | **0.904** | **0.7919** |
| Same blend, new folds + seeds (2026) | — | 0.903 | 0.7896 |
| **Final: blend averaged over both seeds** | — | **0.905** | **0.7890** |

Hyperparameters: LightGBM (lr 0.03, 600 trees, 15 leaves, min_child_samples 40, subsample 0.8, colsample 0.7,
L2 1.0); CatBoost (lr 0.03, 1,000 iterations, depth 6, L2 3.0); Logistic Regression C = 0.3.
Ensembling used equal-weight probability averaging (no weight optimization, to avoid overfitting the OOF predictions).

## 6. Threshold and final submission
Macro F1 is flat (within 0.003 of the best) for thresholds 0.26–0.385. The single best point (0.275) was a one-point
spike, so the **centre of the plateau, 0.3175**, was used. At this threshold (OOF):

|  | Predicted 0 | Predicted 1 |
|---|---|---|
| **True 0** | 7,334 | 606 |
| **True 1** | 557 | 1,103 |

OOF Macro F1 0.7907; readmission recall 0.664, precision 0.645. Test predictions: 459 of 2,400 flagged (19.1%),
consistent with the expected winter rise from 17.3%. Format verified: 2,400 rows, `id` + binary `readmitted_30d`,
same ID order as the sample, no missing values.

Subgroup Macro F1 (OOF): Respiratory 0.790, Emergency 0.793, Elective 0.783, Sepsis 0.761.

## 7. Interpretability (SHAP)
- **CatBoost (engineered):** the top feature is the engineered **instability score**, followed by prior inpatient
  visits, admission type, **shock index**, days since last discharge, **temperature deviation**, **stay per comorbidity**
  and **no-follow-up × comorbidity**.
- **LightGBM (raw):** systolic BP, heart rate, length of stay, follow-up days, temperature, comorbidities and glucose
  dominate, confirming non-linear vital-sign risk.
- Engineered features raised Logistic Regression from 0.672 to 0.755 nested F1, showing they carry real clinical signal.

## 8. Limitations
- Validation scores are estimates; the hidden test score may differ, especially under the winter case-mix shift.
- The blend was selected among five candidates on the same OOF predictions (small selection optimism), partly
  checked by the second-seed run.
- Weaker performance on Sepsis patients.
- Hyperparameters were set sensibly rather than extensively tuned, due to the 2-hour limit.

## 9. Reproducibility
Fixed seeds (42 and 2026), fixed folds, all preprocessing inside the notebook. Runtime ≈ 8 minutes on Colab CPU.
*(Team: write "Verified by Restart session → Run all; submission reproduced with 459 positives" only if your run confirms it.)*

## 10. AI assistance disclosure
AI assistants (Claude by Anthropic, and ChatGPT) were used interactively, with organizer permission, to help write and
debug code and suggest the modelling approach. No programmatic LLM APIs were used. The team ran all code, reviewed every
output and made the final decisions; all reported numbers are actual execution results. The competition data files were
shared with the AI assistant during the session; this was reported to the organizers.
