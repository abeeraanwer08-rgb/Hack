# ===== CELL 1: setup =====
# !pip -q install lightgbm xgboost shap
import pandas as pd, numpy as np, warnings, random
warnings.filterwarnings("ignore")
SEED = 42; random.seed(SEED); np.random.seed(SEED)

# ===== CELL 2: CONFIG (edit when the problem is released) =====
TRAIN_PATH = "/content/train.csv"
TEST_PATH  = "/content/test.csv"
TARGET     = "target"          # label column
ID_COL     = None              # e.g. "id" (kept for submission, not used as feature)
TASK       = "auto"            # "classification" | "regression" | "auto"
METRIC     = "f1"              # "accuracy" | "f1" | "rmse"  (use what the track says)

# ===== CELL 3: load + quick EDA =====
train = pd.read_csv(TRAIN_PATH); test = pd.read_csv(TEST_PATH)
print(train.shape, test.shape); display(train.head())
print(train.isna().mean().sort_values(ascending=False).head(10))
print(train[TARGET].describe() if train[TARGET].dtype != "O" else train[TARGET].value_counts(normalize=True))
if TASK == "auto":
    TASK = "classification" if (train[TARGET].dtype == "O" or train[TARGET].nunique() <= 20) else "regression"
print("TASK =", TASK)

# ===== CELL 4: preprocessing =====
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder

y = train[TARGET]; X = train.drop(columns=[TARGET] + ([ID_COL] if ID_COL else []))
X_test = test.drop(columns=[ID_COL] if ID_COL else [], errors="ignore")[X.columns]
le = None
if TASK == "classification":
    le = LabelEncoder(); y = pd.Series(le.fit_transform(y))
num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=5))]), cat),
])

# ===== CELL 5: models + cross-validation =====
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

if TASK == "classification":
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    multi = y.nunique() > 2
    scoring = {"accuracy": "accuracy", "f1": "f1_macro" if multi else "f1"}[METRIC]
    models = {"logreg": LogisticRegression(max_iter=2000, class_weight="balanced"),
              "rf": RandomForestClassifier(300, n_jobs=-1, random_state=SEED, class_weight="balanced"),
              "lgbm": LGBMClassifier(n_estimators=400, learning_rate=0.05, random_state=SEED, verbose=-1)}
else:
    cv = KFold(5, shuffle=True, random_state=SEED); scoring = "neg_root_mean_squared_error"
    models = {"ridge": Ridge(), "rf": RandomForestRegressor(300, n_jobs=-1, random_state=SEED),
              "lgbm": LGBMRegressor(n_estimators=400, learning_rate=0.05, random_state=SEED, verbose=-1)}

results = {}
for n, m in models.items():
    s = cross_val_score(Pipeline([("pre", pre), ("m", m)]), X, y, cv=cv, scoring=scoring, n_jobs=-1)
    results[n] = s.mean(); print(f"{n:8s} {scoring}: {s.mean():.4f} ± {s.std():.4f}")
best = max(results, key=results.get); print("BEST:", best)

# ===== CELL 6: fit best, interpretability (30% of score!) =====
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
pipe = Pipeline([("pre", pre), ("m", models[best])])
Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.2, random_state=SEED,
                                      stratify=y if TASK == "classification" else None)
pipe.fit(Xtr, ytr)
pi = permutation_importance(pipe, Xva, yva, n_repeats=5, random_state=SEED, scoring=scoring)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
display(imp.head(15)); imp.head(15).iloc[::-1].plot.barh(title="Permutation importance")

# ===== CELL 7: final fit on all data + submission =====
pipe.fit(X, y)
pred = pipe.predict(X_test)
if le is not None: pred = le.inverse_transform(pred)
sub = pd.DataFrame({TARGET: pred})
if ID_COL: sub.insert(0, ID_COL, test[ID_COL].values)   # adjust to the required format!
sub.to_csv("submission.csv", index=False); display(sub.head())
# from google.colab import files; files.download("submission.csv")
