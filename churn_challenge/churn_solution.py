# Churn prediction - full ML workflow. Paste each "# %%" block into a Colab cell.
# In Colab: upload train.csv/test.csv to /content and set DATA = "/content"
# %% Imports
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
import sys
DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
SEED = 42

# %% TASK 1 - EDA
train = pd.read_csv(f"{DATA}/train.csv")
test = pd.read_csv(f"{DATA}/test.csv")
print("Train shape:", train.shape, "| Test shape:", test.shape)
print("\nMissing values (train):\n", train.isna().sum()[lambda s: s > 0])
print("\nDuplicate rows:", train.duplicated().sum(),
      "| duplicate IDs:", train.customer_id.duplicated().sum())
print("\nTarget distribution:\n", train.churn.value_counts(normalize=True).round(3))
print("\nChurn rate by contract:\n", train.groupby("contract_type").churn.mean().round(3))

# %% TASK 2 - Preprocessing (inside a Pipeline => imputer/scaler fit on train only, no leakage)
train = train.drop_duplicates().reset_index(drop=True)
y = train["churn"]
X = train.drop(columns=["churn", "customer_id"])      # ID is not a feature
num_cols = X.select_dtypes("number").columns.tolist()
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
print("\nNumeric:", num_cols, "\nCategorical:", cat_cols)

def make_pre(scale):
    num = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    cat = [("imp", SimpleImputer(strategy="most_frequent")),
           ("ohe", OneHotEncoder(handle_unknown="ignore"))]
    return ColumnTransformer([("num", Pipeline(num), num_cols), ("cat", Pipeline(cat), cat_cols)])

# %% TASK 3 - Split 80:20 (stratified) + train 3 models
X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
models = {
    "LogisticRegression": Pipeline([("pre", make_pre(True)),
                                    ("m", LogisticRegression(max_iter=1000))]),
    "RandomForest": Pipeline([("pre", make_pre(False)),
                              ("m", RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1))]),
    "GradientBoosting": Pipeline([("pre", make_pre(False)),
                                  ("m", GradientBoostingClassifier(random_state=SEED))]),
}
for m in models.values():
    m.fit(X_tr, y_tr)

# %% TASK 4 - Evaluation
def evaluate(pipe, X_, y_):
    p = pipe.predict_proba(X_)[:, 1]; pred = (p >= 0.5).astype(int)
    return dict(accuracy=accuracy_score(y_, pred), precision=precision_score(y_, pred),
                recall=recall_score(y_, pred), f1=f1_score(y_, pred), roc_auc=roc_auc_score(y_, p))
results = pd.DataFrame({n: evaluate(m, X_val, y_val) for n, m in models.items()}).T.round(4)
print("\nValidation results:\n", results.sort_values("roc_auc", ascending=False))
best_name = results.roc_auc.idxmax()
print("Best by ROC-AUC:", best_name)

# %% TASK 5 - Improvement: hyperparameter search (5-fold CV on TRAIN split only, scored by ROC-AUC)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
grids = {
    "GradientBoosting": {"m__n_estimators": [100, 200, 300], "m__learning_rate": [0.02, 0.05, 0.1],
                         "m__max_depth": [2, 3, 4], "m__subsample": [0.7, 0.85, 1.0]},
    "RandomForest": {"m__n_estimators": [200, 400], "m__max_depth": [4, 6, 8, None],
                     "m__min_samples_leaf": [1, 3, 5, 10]},
    "LogisticRegression": {"m__C": [0.01, 0.1, 1, 10]},
}
search = RandomizedSearchCV(models[best_name], grids[best_name], n_iter=15, scoring="roc_auc",
                            cv=cv, random_state=SEED, n_jobs=-1)
search.fit(X_tr, y_tr)
tuned = search.best_estimator_
print("\nBest params:", search.best_params_)
before, after = evaluate(models[best_name], X_val, y_val), evaluate(tuned, X_val, y_val)
print(pd.DataFrame({"before": before, "after_tuning": after}).round(4))

# %% TASK 6 - Final model: refit on ALL labelled data with the tuned params, predict test
final = Pipeline(tuned.steps)           # same structure
final.set_params(**{k: v for k, v in search.best_params_.items()})
final.fit(X, y)
proba = final.predict_proba(test[X.columns])[:, 1]
sub = pd.DataFrame({"customer_id": test.customer_id,
                    "churn_probability": proba.round(4),
                    "predicted_churn": (proba >= 0.5).astype(int)})
# validation of submission rules
assert len(sub) == 300 and sub.notna().all().all()
assert sub.churn_probability.between(0, 1).all() and sub.predicted_churn.isin([0, 1]).all()
assert (sub.customer_id.values == test.customer_id.values).all()
sub.to_csv("submission.csv", index=False)
print("\nsubmission.csv saved:", sub.shape); print(sub.head())
