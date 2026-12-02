# CarePulse 30-Day Readmission — Notebook Log (Cells 0–6)

**Task:** binary classification of `readmitted_30d` (0/1). **Metric:** Macro F1.
**Data:** train 9,600 rows × 27 cols (17.29% positive), test 2,400 rows, 25 features (19 numeric, 6 categorical).
**Validation:** StratifiedKFold(5, shuffle=True, random_state=42), same folds for every model.
Threshold tuned on out-of-fold (OOF) probabilities. "F1_nested" = each fold's threshold chosen on the other 4 folds only (honest estimate).

---

## Cell 0 — Upload files (Colab)

```python
# Cell 0
import os
from google.colab import files

needed = ["train.csv", "test.csv", "sample_submission.csv"]
for f in needed:
    if not os.path.exists(f):
        print(f"Upload: {f}")
        up = files.upload()
        for name in up:                      # fix Colab renames like 'train (1).csv'
            if name != f and name.startswith(f.split(".")[0]):
                os.replace(name, f)

print({f: os.path.exists(f) for f in needed})
```

**Output:**
```
{'train.csv': True, 'test.csv': True, 'sample_submission.csv': True}
```

---

## Cell 1 — Setup and data loading

```python
# Cell 1
import time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 50)

SEED = 42
TARGET = "readmitted_30d"
ID_COL = "id"

t0 = time.time()
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
sample_sub = pd.read_csv("sample_submission.csv")

print("train:", train.shape, "| test:", test.shape, "| sample_sub:", sample_sub.shape)
print("Duplicate IDs  train/test:", train[ID_COL].duplicated().sum(), test[ID_COL].duplicated().sum())
print("ID overlap train-test:", len(set(train[ID_COL]) & set(test[ID_COL])))
print("Sample-sub IDs match test order:", (sample_sub[ID_COL].values == test[ID_COL].values).all())
print("\nTarget distribution:\n", train[TARGET].value_counts(normalize=True).round(4))

cat_cols = train.drop(columns=[ID_COL, TARGET]).select_dtypes("object").columns.tolist()
num_cols = [c for c in train.columns if c not in cat_cols + [ID_COL, TARGET]]
print(f"\n{len(num_cols)} numeric:", num_cols)
print(f"\n{len(cat_cols)} categorical:", cat_cols)

miss = pd.DataFrame({"train_%": train.isna().mean()*100, "test_%": test.isna().mean()*100}).round(2)
print("\nMissing values (%):\n", miss[miss.sum(axis=1) > 0].sort_values("train_%", ascending=False))
print(f"\nTime: {time.time()-t0:.1f}s")
```

**Output:**
```
train: (9600, 27) | test: (2400, 26) | sample_sub: (2400, 2)
Duplicate IDs  train/test: 0 0
ID overlap train-test: 0
Sample-sub IDs match test order: True

Target distribution:
 readmitted_30d
0    0.8271
1    0.1729

19 numeric: ['age_years', 'prior_inpatient_visits_12m', 'prior_er_visits_6m', 'days_since_last_discharge', 'comorbidity_count', 'systolic_bp_mmhg', 'heart_rate_bpm', 'body_temp_celsius', 'oxygen_saturation_pct', 'serum_creatinine_mg_dl', 'blood_glucose_mg_dl', 'hba1c_pct', 'crp_inflammation_mg_l', 'length_of_stay_days', 'num_medications', 'medication_changes_count', 'followup_scheduled_days', 'total_billed_charges_usd', 'portal_registration_mins']

6 categorical: ['admission_type', 'primary_diagnosis_group', 'insurance_tier', 'hospital_unit_code', 'discharge_disposition', 'admission_weekday']

Missing values (%):
                            train_%  test_%
days_since_last_discharge    27.73   27.71
hba1c_pct                    26.94   28.21
followup_scheduled_days      16.50   15.25
crp_inflammation_mg_l        14.54   14.21
serum_creatinine_mg_dl        5.20    5.96
oxygen_saturation_pct         4.07    3.96
systolic_bp_mmhg              3.12    2.50

Time: 0.1s
```

---

## Cell 2 — Exploratory data analysis

```python
# Cell 2
t0 = time.time()
y = train[TARGET]

# 1. Numeric ranges: train vs test (shift / odd values)
desc = pd.DataFrame({
    "tr_mean": train[num_cols].mean(), "te_mean": test[num_cols].mean(),
    "tr_min": train[num_cols].min(), "tr_max": train[num_cols].max(),
    "te_min": test[num_cols].min(), "te_max": test[num_cols].max()}).round(2)
print("NUMERIC SUMMARY\n", desc)

# 2. Exact duplicate rows (ignoring id)
feat = [c for c in train.columns if c not in [ID_COL, TARGET]]
print("\nDuplicate feature rows in train:", train[feat].duplicated().sum())

# 3. Is missingness informative?
print("\nREADMIT RATE: missing vs present")
for c in [c for c in num_cols if train[c].isna().any()]:
    m = train[c].isna()
    print(f"  {c:28s} missing={y[m].mean():.3f}  present={y[~m].mean():.3f}")

# 4. U-shape check: readmit rate across quintiles
print("\nREADMIT RATE BY QUINTILE (low -> high)")
for c in num_cols:
    q = pd.qcut(train[c], 5, duplicates="drop")
    print(f"  {c:28s}", train.groupby(q, observed=True)[TARGET].mean().round(3).values)

# 5. Categorical: risk + train/test share shift
for c in cat_cols:
    tab = pd.DataFrame({"tr_share": train[c].value_counts(normalize=True),
                        "te_share": test[c].value_counts(normalize=True),
                        "readmit": train.groupby(c)[TARGET].mean()}).round(3)
    print(f"\n--- {c} ---\n", tab.sort_values("readmit", ascending=False))

print(f"\nTime: {time.time()-t0:.1f}s")
```

**Output (key parts):**
```
Numeric train/test means and ranges are very similar; no impossible values.
Duplicate feature rows in train: 0

READMIT RATE: missing vs present
  days_since_last_discharge    missing=0.159  present=0.178
  systolic_bp_mmhg             missing=0.193  present=0.172
  oxygen_saturation_pct        missing=0.169  present=0.173
  serum_creatinine_mg_dl       missing=0.170  present=0.173
  hba1c_pct                    missing=0.185  present=0.168
  crp_inflammation_mg_l        missing=0.168  present=0.174
  followup_scheduled_days      missing=0.321  present=0.144

READMIT RATE BY QUINTILE (low -> high)
  age_years                    [0.122 0.142 0.151 0.186 0.271]
  prior_inpatient_visits_12m   [0.152 0.259]
  prior_er_visits_6m           [0.153 0.19  0.268]
  days_since_last_discharge    [0.278 0.168 0.155 0.152 0.138]
  comorbidity_count            [0.095 0.123 0.202 0.242 0.31 ]
  systolic_bp_mmhg             [0.248 0.139 0.134 0.142 0.199]
  heart_rate_bpm               [0.16  0.135 0.135 0.152 0.282]
  body_temp_celsius            [0.188 0.14  0.146 0.149 0.248]
  oxygen_saturation_pct        [0.195 0.183 0.166 0.167 0.152]
  serum_creatinine_mg_dl       [0.145 0.142 0.151 0.175 0.254]
  blood_glucose_mg_dl          [0.193 0.168 0.14  0.137 0.228]
  hba1c_pct                    [0.174 0.153 0.156 0.143 0.218]
  crp_inflammation_mg_l        [0.156 0.159 0.156 0.166 0.233]
  length_of_stay_days          [0.23  0.213 0.127 0.122 0.17 ]
  num_medications              [0.106 0.135 0.147 0.216 0.29 ]
  medication_changes_count     [0.139 0.192 0.215 0.262]
  followup_scheduled_days      [0.146 0.141 0.151 0.127 0.151]
  total_billed_charges_usd     [0.203 0.19  0.153 0.147 0.173]
  portal_registration_mins     [0.174 0.173 0.178 0.175 0.165]

admission_type (tr_share / te_share / readmit):
  Emergency 0.472/0.524/0.221, Trauma_Transfer 0.082/0.080/0.165,
  Urgent 0.235/0.245/0.140, Elective 0.211/0.152/0.105
primary_diagnosis_group:
  Infectious_Sepsis 0.079/0.105/0.272, Renal_Urologic 0.111/0.090/0.246,
  Cardiovascular 0.209/0.215/0.196, Respiratory 0.158/0.203/0.164,
  Metabolic_Endocrine 0.134/0.120/0.158, Neurological 0.081/0.074/0.133,
  Gastrointestinal 0.124/0.102/0.124, Musculoskeletal 0.104/0.092/0.095
insurance_tier:
  Uninsured_SelfPay 0.144/0.148/0.247, Public_Basic 0.343/0.334/0.188,
  Private_Comprehensive 0.212/0.218/0.149, Employer_CoPay 0.301/0.301/0.138
hospital_unit_code (12 units): readmit ranges 0.107 (UNIT_SURG_2) to 0.239 (UNIT_RENAL);
  UNIT_RESP_B share 0.060 train -> 0.090 test
discharge_disposition:
  Against_Medical_Advice 0.041/0.045/0.350, Skilled_Nursing_Facility 0.114/0.115/0.205,
  Home_Health_Aid 0.217/0.220/0.198, Rehab_Center 0.104/0.090/0.166,
  Home_SelfCare 0.524/0.530/0.143
admission_weekday: readmit 0.152–0.192 (weak signal)

Time: 0.2s
```

**Findings:** missing follow-up is strongly informative (0.321 vs 0.144); U-shaped risk for systolic BP, temperature,
glucose, HbA1c; short length of stay is high risk (premature discharge); `portal_registration_mins` is flat (noise
telemetry); test has more Emergency / Respiratory / Sepsis cases (winter shift).

---

## Cell 3 — Clinical feature engineering

```python
# Cell 3
t0 = time.time()
MISS_COLS = ["days_since_last_discharge", "hba1c_pct", "followup_scheduled_days",
             "crp_inflammation_mg_l", "serum_creatinine_mg_dl",
             "oxygen_saturation_pct", "systolic_bp_mmhg"]

def add_features(df):
    d = df.copy()
    # 1) Missingness flags (informative missingness, created before any imputation)
    for c in MISS_COLS:
        d[f"miss_{c}"] = d[c].isna().astype(int)
    d["n_missing"] = d[MISS_COLS].isna().sum(axis=1)
    # 2) U-shaped vital deviations from clinical normal
    d["sbp_dev"] = (d["systolic_bp_mmhg"] - 120).abs()
    d["hr_dev"] = (d["heart_rate_bpm"] - 75).abs()
    d["temp_dev"] = (d["body_temp_celsius"] - 37.0).abs()
    d["glu_dev"] = (d["blood_glucose_mg_dl"] - 110).abs()
    d["hba1c_dev"] = (d["hba1c_pct"] - 5.7).abs()
    d["spo2_deficit"] = 100 - d["oxygen_saturation_pct"]
    # 3) Abnormal clinical flags + instability score
    flags = {
        "f_hypotension": d["systolic_bp_mmhg"] < 100,
        "f_hypertension": d["systolic_bp_mmhg"] > 160,
        "f_tachy": d["heart_rate_bpm"] > 100,
        "f_fever": d["body_temp_celsius"] >= 38.0,
        "f_hypotherm": d["body_temp_celsius"] < 36.0,
        "f_hypoxia": d["oxygen_saturation_pct"] < 92,
        "f_hypoglyc": d["blood_glucose_mg_dl"] < 70,
        "f_hyperglyc": d["blood_glucose_mg_dl"] > 200,
        "f_renal": d["serum_creatinine_mg_dl"] > 1.5,
        "f_crp_high": d["crp_inflammation_mg_l"] > 20,
    }
    for k, v in flags.items():
        d[k] = v.astype(int)
    d["instability_score"] = d[list(flags)].sum(axis=1)
    # 4) Hemodynamic ratio
    d["shock_index"] = d["heart_rate_bpm"] / d["systolic_bp_mmhg"]
    # 5) Premature discharge
    d["short_los"] = (d["length_of_stay_days"] < 2).astype(int)
    d["premature_unstable"] = d["short_los"] * d["instability_score"]
    d["los_per_comorb"] = d["length_of_stay_days"] / (d["comorbidity_count"] + 1)
    # 6) Utilization, care intensity, risk interactions
    d["total_prior_visits"] = d["prior_inpatient_visits_12m"] + d["prior_er_visits_6m"]
    d["recent_discharge_30d"] = (d["days_since_last_discharge"] <= 30).astype(int)
    d["med_burden"] = d["num_medications"] * (d["medication_changes_count"] + 1)
    d["age_x_comorb"] = d["age_years"] * d["comorbidity_count"]
    d["charges_per_day"] = d["total_billed_charges_usd"] / d["length_of_stay_days"]
    d["ama"] = (d["discharge_disposition"] == "Against_Medical_Advice").astype(int)
    d["no_followup_x_comorb"] = d["miss_followup_scheduled_days"] * d["comorbidity_count"]
    return d

train_fe = add_features(train)
test_fe = add_features(test)

# Categorical dtype with identical categories in train and test (no target info used)
for c in cat_cols:
    cats = sorted(set(train[c].dropna()) | set(test[c].dropna()))
    train_fe[c] = pd.Categorical(train_fe[c], categories=cats)
    test_fe[c] = pd.Categorical(test_fe[c], categories=cats)
    unseen = set(test[c].dropna()) - set(train[c].dropna())
    if unseen: print(f"WARNING unseen test categories in {c}: {unseen}")

RAW_FEATS = num_cols + cat_cols
FE_FEATS = [c for c in train_fe.columns if c not in [ID_COL, TARGET]]
NEW_FEATS = [c for c in FE_FEATS if c not in RAW_FEATS]

print("Raw features:", len(RAW_FEATS), "| Engineered total:", len(FE_FEATS), "| New:", len(NEW_FEATS))
print("New features:", NEW_FEATS)
print("Inf values train/test:", np.isinf(train_fe[NEW_FEATS].select_dtypes("number")).sum().sum(),
      np.isinf(test_fe[NEW_FEATS].select_dtypes("number")).sum().sum())
print("Column order identical:", list(train_fe[FE_FEATS].columns) == list(test_fe[FE_FEATS].columns))
print(f"Time: {time.time()-t0:.1f}s")
```

**Output:**
```
Raw features: 25 | Engineered total: 61 | New: 36
New features: ['miss_days_since_last_discharge', 'miss_hba1c_pct', 'miss_followup_scheduled_days', 'miss_crp_inflammation_mg_l', 'miss_serum_creatinine_mg_dl', 'miss_oxygen_saturation_pct', 'miss_systolic_bp_mmhg', 'n_missing', 'sbp_dev', 'hr_dev', 'temp_dev', 'glu_dev', 'hba1c_dev', 'spo2_deficit', 'f_hypotension', 'f_hypertension', 'f_tachy', 'f_fever', 'f_hypotherm', 'f_hypoxia', 'f_hypoglyc', 'f_hyperglyc', 'f_renal', 'f_crp_high', 'instability_score', 'shock_index', 'short_los', 'premature_unstable', 'los_per_comorb', 'total_prior_visits', 'recent_discharge_30d', 'med_burden', 'age_x_comorb', 'charges_per_day', 'ama', 'no_followup_x_comorb']
Inf values train/test: 0 0
Column order identical: True
Time: 0.2s
```

---

## Cell 4 — CV framework, LightGBM baseline, threshold tuning, fallback submission

```python
# Cell 4
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score

y = train[TARGET].values
FOLDS = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(train_fe, y))
THR_GRID = np.arange(0.05, 0.80, 0.005)
RESULTS = {}

def macro_f1(y_true, p, t):
    return f1_score(y_true, (p >= t).astype(int), average="macro")

def best_threshold(y_true, p):
    s = [macro_f1(y_true, p, t) for t in THR_GRID]
    i = int(np.argmax(s)); return THR_GRID[i], s[i]

def nested_threshold_f1(y_true, oof):
    """Honest F1: each fold's threshold is chosen on the OTHER 4 folds only."""
    pred = np.zeros(len(y_true), dtype=int)
    for _, va in FOLDS:
        mask = np.ones(len(y_true), bool); mask[va] = False
        t, _ = best_threshold(y_true[mask], oof[mask])
        pred[va] = (oof[va] >= t).astype(int)
    return f1_score(y_true, pred, average="macro")

def record(name, oof, test_pred, secs):
    t, f1_t = best_threshold(y, oof)
    fold_f1 = [macro_f1(y[va], oof[va], t) for _, va in FOLDS]
    RESULTS[name] = dict(oof=oof, test=test_pred, thr=t)
    row = dict(AUC=roc_auc_score(y, oof), F1_at_0_5=macro_f1(y, oof, 0.5), threshold=t,
               F1_tuned=f1_t, F1_nested=nested_threshold_f1(y, oof),
               fold_F1_std=np.std(fold_f1), test_pos_rate=(test_pred >= t).mean(), secs=secs)
    RESULTS[name]["summary"] = row
    print(f"{name}: " + " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    print("   fold F1:", np.round(fold_f1, 4))

LGB_PARAMS = dict(objective="binary", learning_rate=0.03, n_estimators=600, num_leaves=15,
                  min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                  reg_lambda=1.0, random_state=SEED, n_jobs=-1, verbose=-1)

def run_lgb(feats, params=LGB_PARAMS):
    Xtr, Xte = train_fe[feats], test_fe[feats]
    oof, tp = np.zeros(len(Xtr)), np.zeros(len(Xte))
    for tr, va in FOLDS:
        m = lgb.LGBMClassifier(**params).fit(Xtr.iloc[tr], y[tr])
        oof[va] = m.predict_proba(Xtr.iloc[va])[:, 1]
        tp += m.predict_proba(Xte)[:, 1] / len(FOLDS)
    return oof, tp

print(f"Eligible training records: {len(train_fe)} | per fold: train={len(FOLDS[0][0])}, valid={len(FOLDS[0][1])}")
print("Validation: StratifiedKFold(5, shuffle, seed=42) | Model: LightGBM")
print("Params:", {k: LGB_PARAMS[k] for k in ['learning_rate','n_estimators','num_leaves','min_child_samples','subsample','colsample_bytree','reg_lambda']}, "\n")

for name, feats in [("LGB_raw", RAW_FEATS), ("LGB_fe", FE_FEATS)]:
    print(f"Training {name} on {len(feats)} features...")
    t0 = time.time(); oof, tp = run_lgb(feats)
    record(name, oof, tp, time.time() - t0)

# ---- Fallback submission from the better model (by honest nested F1) ----
best = max(RESULTS, key=lambda k: RESULTS[k]["summary"]["F1_nested"])
sub = sample_sub[[ID_COL]].copy()
sub[TARGET] = (RESULTS[best]["test"] >= RESULTS[best]["thr"]).astype(int)
assert len(sub) == 2400 and sub[TARGET].isin([0, 1]).all() and (sub[ID_COL] == test[ID_COL]).all()
sub.to_csv("submission.csv", index=False)
sub.to_csv(f"submission_v1_{best}.csv", index=False)
print(f"\nSaved submission.csv from {best} | predicted positive rate: {sub[TARGET].mean():.3f}")
```

**Output:**
```
Eligible training records: 9600 | per fold: train=7680, valid=1920
Validation: StratifiedKFold(5, shuffle, seed=42) | Model: LightGBM
Params: {'learning_rate': 0.03, 'n_estimators': 600, 'num_leaves': 15, 'min_child_samples': 40, 'subsample': 0.8, 'colsample_bytree': 0.7, 'reg_lambda': 1.0}

Training LGB_raw on 25 features...
LGB_raw: AUC=0.8992 | F1_at_0_5=0.7614 | threshold=0.3250 | F1_tuned=0.7877 | F1_nested=0.7852 | fold_F1_std=0.0131 | test_pos_rate=0.1925 | secs=8.8376
   fold F1: [0.7694 0.8015 0.7747 0.7983 0.7949]
Training LGB_fe on 61 features...
LGB_fe: AUC=0.8982 | F1_at_0_5=0.7660 | threshold=0.3000 | F1_tuned=0.7835 | F1_nested=0.7821 | fold_F1_std=0.0154 | test_pos_rate=0.2104 | secs=11.0513
   fold F1: [0.7719 0.8098 0.7649 0.7851 0.7859]

Saved submission.csv from LGB_raw | predicted positive rate: 0.193
```

---

## Cell 5 — Logistic Regression + CatBoost comparison (CatBoost part interrupted)

```python
# Cell 5
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
try:
    from catboost import CatBoostClassifier
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "catboost"])
    from catboost import CatBoostClassifier

def run_cv(make_model, feats, to_input=lambda X: X):
    Xtr, Xte = to_input(train_fe[feats]), to_input(test_fe[feats])
    oof, tp = np.zeros(len(Xtr)), np.zeros(len(Xte))
    for tr, va in FOLDS:
        m = make_model(feats).fit(Xtr.iloc[tr], y[tr])   # preprocessing fitted on train fold only
        oof[va] = m.predict_proba(Xtr.iloc[va])[:, 1]
        tp += m.predict_proba(Xte)[:, 1] / len(FOLDS)
    return oof, tp

def make_lr(feats):
    cats = [c for c in feats if c in cat_cols]
    nums = [c for c in feats if c not in cat_cols]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats)])
    return make_pipeline(pre, LogisticRegression(C=0.3, max_iter=3000))

CB_PARAMS = dict(iterations=1000, learning_rate=0.03, depth=6, l2_leaf_reg=3.0,
                 random_seed=SEED, verbose=0, thread_count=-1)
def make_cb(feats):
    return CatBoostClassifier(**CB_PARAMS, cat_features=[c for c in feats if c in cat_cols])
def cb_input(X):
    X = X.copy()
    for c in X.columns:
        if c in cat_cols: X[c] = X[c].astype(str)
    return X

print(f"Records: {len(train_fe)} | per fold train={len(FOLDS[0][0])}, valid={len(FOLDS[0][1])} | same 5 folds")
print("LR: median impute + scale + one-hot (fit per fold), C=0.3")
print("CatBoost:", CB_PARAMS, "\n")

for name, maker, feats, inp in [
        ("LR_raw", make_lr, RAW_FEATS, lambda X: X),
        ("LR_fe",  make_lr, FE_FEATS,  lambda X: X),
        ("CB_raw", make_cb, RAW_FEATS, cb_input),
        ("CB_fe",  make_cb, FE_FEATS,  cb_input)]:
    print(f"Training {name} on {len(feats)} features...")
    t0 = time.time(); oof, tp = run_cv(maker, feats, inp)
    record(name, oof, tp, time.time() - t0)

summary = pd.DataFrame({k: v["summary"] for k, v in RESULTS.items()}).T.astype(float).round(4)
print("\nMODEL COMPARISON (sorted by honest nested F1)\n", summary.sort_values("F1_nested", ascending=False))
```

**Output (CatBoost was too slow and the cell was interrupted during CB_raw):**
```
Records: 9600 | per fold train=7680, valid=1920 | same 5 folds
LR: median impute + scale + one-hot (fit per fold), C=0.3
CatBoost: {'iterations': 1000, 'learning_rate': 0.03, 'depth': 6, 'l2_leaf_reg': 3.0, 'random_seed': 42, 'verbose': 0, 'thread_count': -1}

Training LR_raw on 25 features...
LR_raw: AUC=0.7641 | F1_at_0_5=0.5980 | threshold=0.2800 | F1_tuned=0.6733 | F1_nested=0.6722 | fold_F1_std=0.0083 | test_pos_rate=0.2087 | secs=0.9781
   fold F1: [0.6861 0.6722 0.6783 0.6676 0.6621]
Training LR_fe on 61 features...
LR_fe: AUC=0.8712 | F1_at_0_5=0.7351 | threshold=0.3250 | F1_tuned=0.7584 | F1_nested=0.7548 | fold_F1_std=0.0178 | test_pos_rate=0.2021 | secs=2.4667
   fold F1: [0.7385 0.7864 0.7528 0.7701 0.7433]
Training CB_raw on 25 features...   <-- stalled / interrupted
```

---

## Cell 6 — CatBoost with per-fold progress (NOT YET RUN)

```python
# Cell 6
CB_PARAMS = dict(iterations=1000, learning_rate=0.03, depth=6, l2_leaf_reg=3.0,
                 one_hot_max_size=12, random_seed=SEED, verbose=0, thread_count=-1)

def run_cv_progress(make_model, feats, to_input):
    Xtr, Xte = to_input(train_fe[feats]), to_input(test_fe[feats])
    oof, tp = np.zeros(len(Xtr)), np.zeros(len(Xte))
    for k, (tr, va) in enumerate(FOLDS):
        t1 = time.time()
        m = make_model(feats).fit(Xtr.iloc[tr], y[tr])
        oof[va] = m.predict_proba(Xtr.iloc[va])[:, 1]
        tp += m.predict_proba(Xte)[:, 1] / len(FOLDS)
        print(f"   fold {k+1}/5 done in {time.time()-t1:.1f}s | fold AUC={roc_auc_score(y[va], oof[va]):.4f}", flush=True)
    return oof, tp

print(f"Records: {len(train_fe)} | per fold train={len(FOLDS[0][0])}, valid={len(FOLDS[0][1])} | same 5 folds")
print("CatBoost:", CB_PARAMS, "\n")

for name, feats in [("CB_fe", FE_FEATS), ("CB_raw", RAW_FEATS)]:
    print(f"Training {name} on {len(feats)} features...", flush=True)
    t0 = time.time(); oof, tp = run_cv_progress(make_cb, feats, cb_input)
    record(name, oof, tp, time.time() - t0)

summary = pd.DataFrame({k: v["summary"] for k, v in RESULTS.items()}).T.astype(float).round(4)
print("\nMODEL COMPARISON (sorted by honest nested F1)\n", summary.sort_values("F1_nested", ascending=False))
```

**Output:** not run yet.

---

## Results so far (all on the same 5 stratified folds)

| Model | Features | AUC | F1 @0.5 | Threshold | F1 tuned | F1 nested (honest) | Fold std |
|---|---|---|---|---|---|---|---|
| LGB_raw | 25 | 0.8992 | 0.7614 | 0.325 | 0.7877 | **0.7852** | 0.0131 |
| LGB_fe | 61 | 0.8982 | 0.7660 | 0.300 | 0.7835 | 0.7821 | 0.0154 |
| LR_fe | 61 | 0.8712 | 0.7351 | 0.325 | 0.7584 | 0.7548 | 0.0178 |
| LR_raw | 25 | 0.7641 | 0.5980 | 0.280 | 0.6733 | 0.6722 | 0.0083 |

Current `submission.csv`: LGB_raw, threshold 0.325, predicted test positive rate 0.193.
