# FinVantage SME Credit Default Risk - Team Data Minions
# End-to-end pipeline: raw data -> features -> 5-model ensemble -> tuned threshold -> submission.csv
# Validation: 5-fold stratified CV repeated 3 times (same splits for every model).
import os, time, random, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from scipy.ndimage import uniform_filter1d
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from interpret.glassbox import ExplainableBoostingClassifier

SEED = 42; random.seed(SEED); np.random.seed(SEED)
DATA_DIR = os.environ.get("DATA_DIR", "/content")
TRAIN, TEST_F, SAMPLE = "train.csv", "test.xlsx", "sample_submission.xlsx"
TARGET = "default_risk"

# ---------- 1. Load ----------
train = pd.read_csv(os.path.join(DATA_DIR, TRAIN))
test = pd.read_excel(os.path.join(DATA_DIR, TEST_F))
sample = pd.read_excel(os.path.join(DATA_DIR, SAMPLE))
assert (test["id"].values == sample["id"].values).all()
y = train[TARGET].reset_index(drop=True)
print("train", train.shape, "test", test.shape, "default rate", round(y.mean(), 3))

# ---------- 2. Feature engineering (domain financial ratios) ----------
def fe(df):
    df = df.copy(); e = 1e-6
    df["loan_to_revenue"] = df.loan_amount_requested / (df.annual_revenue + e)      # leverage of the request
    df["collateral_cov"]  = df.collateral_value / (df.loan_amount_requested + e)    # security coverage
    df["burn_deficit"]    = df.monthly_burn_rate * 12 / (df.annual_revenue + e)     # cost vs revenue
    df["balance_to_burn"] = df.average_daily_bank_balance / (df.monthly_burn_rate + e)  # liquidity runway
    df["loan_to_capital"] = df.loan_amount_requested / (df.registered_capital + e)
    df["monthly_pay"]     = df.loan_amount_requested / df.loan_term_months
    df["pay_to_burn"]     = df.monthly_pay / (df.monthly_burn_rate + e)             # repayment burden
    df["collat_missing"]  = df.collateral_value.isna().astype(int)                  # unsecured flag
    for c in df.columns:
        if c != "id" and not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype("category")
    return df

X = fe(train.drop(columns=[TARGET, "id"]))
X_test = fe(test.drop(columns=["id"]))
cat_cols = list(X.select_dtypes("category").columns)
for c in cat_cols:
    X_test[c] = pd.Categorical(X_test[c], categories=X[c].cat.categories)
def as_str(d):                      # CatBoost / EBM take string categories
    d = d.copy()
    for c in cat_cols: d[c] = d[c].astype(object).fillna("nan").astype(str)  # same on any pandas version
    return d
X_s, X_test_s = as_str(X), as_str(X_test)

# ---------- 3. Models (all shallow: the signal is mostly additive) ----------
LGB_PRM = dict(n_estimators=800, learning_rate=0.02, num_leaves=4, min_child_samples=40, subsample=0.8,
               subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, verbose=-1)
MODELS = {
    "lgb":    (lambda s: lgb.LGBMClassifier(**LGB_PRM, random_state=s), "cat", [SEED, 7, 2024]),
    "xgb":    (lambda s: xgb.XGBClassifier(n_estimators=800, learning_rate=0.02, max_depth=2, subsample=0.8,
                   colsample_bytree=0.7, reg_lambda=1, enable_categorical=True, tree_method="hist",
                   random_state=s, eval_metric="auc"), "cat", [SEED, 7, 2024]),
    "cat":    (lambda s: CatBoostClassifier(iterations=800, learning_rate=0.03, depth=4, l2_leaf_reg=5,
                   random_seed=s, verbose=0, cat_features=cat_cols), "str", [SEED]),
    "cat_d3": (lambda s: CatBoostClassifier(iterations=1200, learning_rate=0.03, depth=3, l2_leaf_reg=5,
                   random_seed=s, verbose=0, cat_features=cat_cols), "str", [SEED]),
    "ebm":    (lambda s: ExplainableBoostingClassifier(interactions=10, outer_bags=4, learning_rate=0.02,
                   max_rounds=3000, random_state=s, n_jobs=-1), "str", [SEED]),
}

# ---------- 4. Repeated stratified CV: out-of-fold + averaged test predictions ----------
rcv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
splits = list(rcv.split(X, y))
OOF, TEST = {}, {}
t0 = time.time()
for name, (make, kind, seeds) in MODELS.items():
    A, At = (X, X_test) if kind == "cat" else (X_s, X_test_s)
    o = np.zeros((3, len(A))); t = np.zeros(len(At)); n = 0
    for s in seeds:
        for i, (tr, va) in enumerate(splits):
            m = make(s).fit(A.iloc[tr], y.iloc[tr])
            o[i // 5, va] += m.predict_proba(A.iloc[va])[:, 1] / len(seeds)
            t += m.predict_proba(At)[:, 1]; n += 1
    OOF[name], TEST[name] = o, t / n
    print(f"{name:7s} AUC {np.mean([roc_auc_score(y, r) for r in o]):.4f} | {time.time()-t0:.0f}s")

# ---------- 5. Equal-weight blend + Macro-F1 threshold (0.001 grid, smoothed +-0.01) ----------
TH = np.round(np.arange(0.25, 0.65, 0.001), 3)
yv = y.values; NPOS = yv.sum(); N = len(yv)
def f1_curve(p):
    pred = p[None, :] > TH[:, None]
    tp = (pred & (yv == 1)).sum(1); fp = (pred & (yv == 0)).sum(1)
    fn = NPOS - tp; tn = N - tp - fp - fn
    return 0.5 * (2*tp / (2*tp + fp + fn) + 2*tn / (2*tn + fn + fp))
smooth = lambda c: uniform_filter1d(c, size=21, mode="nearest")

names = list(MODELS)
curves = np.array([f1_curve(np.mean([OOF[n][r] for n in names], axis=0)) for r in range(3)])
held = []                                   # leave-one-repeat-out check of the threshold choice
for r in range(3):
    t_sel = smooth(curves[[k for k in range(3) if k != r]].mean(0)).argmax()
    held.append(curves[r, t_sel])
best_t = smooth(curves.mean(0)).argmax(); THRESH = TH[best_t]
print(f"Blend OOF Macro F1 {curves.mean(0)[best_t]:.4f} | held-out (LORO) {np.mean(held):.4f} | threshold {THRESH:.3f}")

# ---------- 6. Submission ----------
p_test = np.mean([TEST[n] for n in names], axis=0)
sub = pd.DataFrame({"id": test["id"], "default_risk": (p_test > THRESH).astype(int)})
assert sub.shape == (len(sample), 2) and sub.isna().sum().sum() == 0
sub.to_csv("submission.csv", index=False)
print("saved submission.csv", sub["default_risk"].value_counts().to_dict())

# ---------- 7. Interpretability: LightGBM SHAP (built-in) ----------
full = lgb.LGBMClassifier(**LGB_PRM, random_state=SEED).fit(X, y)
shap = full.predict(X, pred_contrib=True)[:, :-1]
imp = pd.Series(np.abs(shap).mean(0), index=X.columns).sort_values(ascending=False)
print("Top features by mean |SHAP|:\n", imp.head(10).round(3))
try:
    import matplotlib.pyplot as plt
    imp.head(12).iloc[::-1].plot.barh(title="Mean |SHAP| (LightGBM)", figsize=(7, 5))
    plt.tight_layout(); plt.savefig("feature_importance.png", dpi=150)
except Exception as ex:
    print("plot skipped:", ex)
