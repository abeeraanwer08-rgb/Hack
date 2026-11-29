# FinVantage SME Credit Default Risk — Technical Report

**Team:** Data Minions · **Leader:** Abdullah  
**Competition:** Capital Youth Expo 2026 · Applied AI/ML Challenge (Competition 06)  
**Task:** Binary classification of working-capital loan default (`default_risk`), evaluated by Macro F1

---

## 1. Summary

| Item | Value |
|---|---|
| Final model | Equal-weight average of 5 shallow models: LightGBM, XGBoost, CatBoost (depth 4), CatBoost (depth 3), Explainable Boosting Machine |
| Decision threshold | 0.393 (tuned for Macro F1 on out-of-fold predictions) |
| Validation | Stratified 5-fold CV repeated 3 times (15 folds), identical splits for every model |
| Out-of-fold Macro F1 | **0.8286** (held-out, leave-one-repeat-out: **0.8284**) |
| Out-of-fold ROC AUC (single models) | 0.924 – 0.926 |
| Training data | Only the official `train.csv` (8,000 rows); no external data |

## 2. Data and preprocessing

- 8,000 training rows, 2,000 test rows, 22 features; default rate 15.8% (imbalanced).
- Missing values: `collateral_value` 22.3%, `payment_delay_days_avg` 7.7%, `credit_score` 5.9%, `cash_reserve_months` 4.3%, `overdraft_usage_frequency` 3.8%.
- Missing values were **kept as missing** for the tree models and EBM (they handle NaN natively). Missing collateral is itself informative: those applicants default at 34.5% vs 10.4%.
- Categorical columns (business type, overdraft frequency, tax status, loan purpose, weekday) use native categorical handling (LightGBM/XGBoost categories, CatBoost/EBM string categories). Test categories are aligned to the training categories.
- No scaling is needed for the tree models. The logistic-regression experiments used median imputation and a quantile transform.

## 3. Feature engineering

We built financial ratios that underwriters actually use:

| Feature | Definition | Meaning |
|---|---|---|
| `loan_to_revenue` | loan / annual revenue | Size of the request relative to the business |
| `collateral_cov` | collateral value / loan | How well the loan is secured |
| `burn_deficit` | 12 × monthly burn / annual revenue | Cost pressure vs revenue |
| `balance_to_burn` | avg daily bank balance / monthly burn | Liquidity runway |
| `loan_to_capital` | loan / registered capital | Leverage vs equity base |
| `monthly_pay` | loan / term | Repayment amount per month |
| `pay_to_burn` | monthly payment / monthly burn | Repayment burden on operations |
| `collat_missing` | collateral missing flag | Unsecured application |

**Ablation (tuned LightGBM, 3×5 CV):** removing the engineered ratios reduced AUC from 0.9257 to 0.9237 and Macro F1 from 0.8248 to 0.8237, so they were kept. `collateral_cov` ranked #2 in EBM importance and #3–4 in SHAP and permutation importance. Removing weekday, applicant age or application duration changed F1 by under 0.0015 (below the noise level), so all original features were kept.

A second, larger feature set (missing flags for every column and 8 interaction terms) **lowered** CV performance (F1 0.8191 vs 0.8228), so it was rejected.

## 4. Validation strategy

- **Repeated stratified K-fold** (5 folds × 3 repeats, seed 42), using the same splits for every model so comparisons are fair.
- **Metric-aligned selection:** models, blends and thresholds were chosen by Macro F1, not accuracy or AUC.
- **Overfitting control (leave-one-repeat-out, LORO):** ensemble choice and threshold were selected on 2 repeats and scored on the third, rotating through all three. Only changes that improved the held-out score by at least 0.001–0.002 were accepted.
- **Threshold smoothing:** the F1-vs-threshold curve (0.001 grid) was averaged over a ±0.01 window before choosing the threshold, to avoid picking a noisy spike.
- **Test predictions** are the average of all fold models, which keeps them on the same probability scale the threshold was tuned on.

## 5. Experiments and results

**Single models** (3×5 repeated CV; F1 = held-out LORO Macro F1):

| Model | Key settings | AUC | Macro F1 (LORO) |
|---|---|---|---|
| Logistic regression | quantile features, one-hot | 0.9003 | 0.7892* |
| Spline logistic regression | cubic splines (6 knots) | 0.9180 | 0.8107 |
| LightGBM (tuned) | 800 trees, lr 0.02, 4 leaves, 3 seeds | 0.9259 | 0.8234 |
| XGBoost | 800 trees, lr 0.02, depth 2, 3 seeds | 0.9261 | 0.8235 |
| CatBoost | 800 iters, lr 0.03, depth 4, l2 5 | 0.9239 | 0.8236 |
| CatBoost (shallow) | 1200 iters, lr 0.03, depth 3, l2 5 | 0.9236 | 0.8253 |
| EBM | 10 interactions, 4 outer bags, lr 0.02 | 0.9244 | 0.8220 |

\*Mean of per-repeat best F1, not LORO.

**Hyperparameter search:** a 12-configuration random search over LightGBM showed that **very shallow trees (4 leaves) were best**. CatBoost depth 3 also beat depths 4 and 6, which suggests the signal is mostly additive.

**Class weighting** (`scale_pos_weight` = 2) did not help (F1 0.8245 / 0.8238 vs 0.8255 / 0.8263). Once the threshold is tuned for F1, reweighting mainly shifts the threshold.

**Ensembles** (LORO Macro F1, threshold tuned on a 0.001 grid):

| Ensemble | LORO F1 |
|---|---|
| Equal: LGB + XGB + CatBoost | 0.8271 |
| Equal: LGB + XGB + CatBoost-d3 + EBM | 0.8279 |
| **Equal: LGB + XGB + CatBoost + CatBoost-d3 + EBM (final)** | **0.8284** |
| Weight-searched blend (4 models) | 0.8266 (in-sample 0.8282, overfit) |
| Stacking (logistic-regression meta-model, nested CV) | 0.8244 |

**Other model families:** scikit-learn HistGradientBoosting (LORO F1 0.8203), Random Forest (0.8086) and Extra Trees (0.8062) were weaker than the shallow boosters. Adding them to the final blend changed LORO F1 by +0.0001 (HGB, noise) or lowered it (RF −0.0037, ET −0.0025), so they were not used.

Weighted blending and stacking looked better on the data used for selection but worse on held-out repeats, so we chose the **simple equal-weight average**.

**Threshold:** F1 stays between 0.8267 and 0.8286 for thresholds 0.37–0.41, so the choice of 0.393 is stable. The default 0.5 threshold gave a lower score (0.8201 for the earlier 2-model blend).

## 6. Interpretability and error analysis

**Main drivers** (consistent across LightGBM SHAP, permutation importance and EBM):

1. `debt_to_equity_ratio`, the strongest driver in all three methods
2. `credit_score`
3. `collateral_cov` and `collateral_value`, plus the `collat_missing` flag
4. `cash_reserve_months`
5. `tax_compliance_status`
6. `loan_purpose` and `business_type`

**How each driver changes risk** (EBM shape functions; contribution to default log-odds, where positive means riskier):

| Feature | Learned effect |
|---|---|
| `debt_to_equity_ratio` | Flat and protective up to about 2.5 (−0.7 to 0). Risk rises steeply above 3: +0.6 at 3.0, +2.8 at 4.0, +7 above 5. This is the main cliff in the data. |
| `credit_score` | A step change near 650–670. Below it risk is elevated (+0.9 to +1.9); above it risk is lower (−0.3 to −0.6). |
| `collateral_cov` | Risk falls steadily as the loan becomes better secured: +0.5 when collateral covers under half the loan, −1.1 at 1.65× coverage. |
| `cash_reserve_months` | High risk with under about 1.5 months of reserves (+1.2 at 0.3 months). Flat beyond about 3 months. |
| `tax_compliance_status` | Compliant −0.30, Delayed filings +0.50, Under review +1.18, Non-compliant +1.68. |
| `collat_missing` | An unsecured application adds +0.79, against −0.23 when collateral is present. |

These shapes match lending intuition. They also explain why shallow models win: the risk comes from a few threshold effects that add up, not from complex interactions.

**Error analysis** (out-of-fold, final blend):

- **Calibration is good:** within each predicted-probability bin, the actual default rate matches (e.g. 0.4–0.5 → 0.486; 0.9–1.0 → 0.990).
- **Missed defaults look like safe borrowers:** 178 of 436 false negatives score below 0.15. Compared with the defaults we catch, they have much lower debt-to-equity, higher credit scores and fewer payment delays.
- **Where the misses are:** they concentrate in "clean" segments. Applicants who never use an overdraft have F1 0.749, and tax-compliant applicants have F1 0.788.
- **False positives are the mirror image:** risky-looking applicants who repaid.
- **No new signal in the missed group:** a separate model trained only on low-risk-looking applicants (AUC 0.695) ranked them worse than the main blend (AUC 0.766). These defaults appear unpredictable from the 22 features, which sets a practical ceiling of about 0.83 Macro F1.
- **No segment is mishandled:** business type, loan purpose and weekday perform evenly.

## 7. Reproducibility

- `solution.py` (also provided as a notebook) runs end to end: raw files → features → 3×5 CV for 5 models → blend → threshold → `submission.csv` → SHAP importance plot.
- All random seeds are fixed (42, plus 7 and 2024 for the seed-averaged LightGBM/XGBoost).
- Library versions are in `requirements.txt`: pandas 2.2.3, numpy 2.4.6, scikit-learn 1.6.1, lightgbm 4.6.0, xgboost 3.4.1, catboost 1.2.10, interpret-core 0.7.8.
- Runtime is about 3–5 minutes on a Colab CPU.

## 8. AI tool disclosure, pretrained models and compute

- **AI assistance:** we used **Claude (Anthropic)** through its interactive chat interface (Claude Code) for coding assistance, debugging, experiment planning and drafting this report.
    - Every suggestion was run, checked and understood by the team.
    - All scores in this report come from our own runs.
    - With the organizers' permission, the competition files were shared with the assistant. The assistant also test-ran the final `solution.py` in its own sandbox to check that it reproduces our results.
- **No programmatic LLM use:** no LLM API, SDK or automated prompting was used anywhere in the pipeline.
- **Pretrained models:** none. Every model was trained from scratch on `train.csv`.
- **External data:** none.
- **Compute:** Google Colab (GPU runtime selected, but all models trained on CPU).
