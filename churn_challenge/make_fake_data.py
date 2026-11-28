"""Generates a STAND-IN dataset with the challenge schema (only for testing the pipeline).
Replace data/ with your real train.csv / test.csv / sample_submission.csv."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
def make(n, start, with_target):
    df = pd.DataFrame({
        "customer_id": np.arange(start, start+n),
        "age": rng.integers(18, 80, n).astype(float),
        "tenure_months": rng.integers(1, 72, n).astype(float),
        "monthly_charges": rng.normal(70, 25, n).clip(15, 150),
        "support_calls": rng.poisson(2, n).astype(float),
        "internet_type": rng.choice(["Fiber","DSL","None"], n, p=[.4,.4,.2]),
        "contract_type": rng.choice(["Monthly","Yearly","Two-year"], n, p=[.55,.25,.2]),
        "late_payments": rng.poisson(1, n).astype(float),
        "satisfaction_score": rng.integers(1, 11, n).astype(float),
    })
    if with_target:
        z = (-1 + .35*df.support_calls + .4*df.late_payments - .3*df.satisfaction_score
             - .03*df.tenure_months + .015*df.monthly_charges
             + (df.contract_type=="Monthly")*1.2 - (df.contract_type=="Two-year")*.8
             + (df.internet_type=="Fiber")*.5 + rng.normal(0, 1, n) + 1.5)
        df["churn"] = (rng.random(n) < 1/(1+np.exp(-z))).astype(int)
    for c in ["age","monthly_charges","satisfaction_score","internet_type"]:
        df.loc[rng.random(n) < .05, c] = np.nan
    return df
make(1500, 1, True).to_csv("data/train.csv", index=False)
t = make(300, 10001, False); t.to_csv("data/test.csv", index=False)
pd.DataFrame({"customer_id": t.customer_id, "churn_probability": .5, "predicted_churn": 0}).to_csv("data/sample_submission.csv", index=False)
