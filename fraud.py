"""Adds SIMULATED, labelled fraud to a COPY of the real Berka debits, then compares detectors."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_score, recall_score, f1_score, average_precision_score
rng = np.random.default_rng(40)
t = pd.read_csv("data/trans.asc", sep=";", low_memory=False)
t = t[(t.type != "PRIJEM") & (t.amount > 0)][[
    "account_id", "date", "amount", "balance"]].copy()
t["date"] = pd.to_datetime(t.date.astype(str), format="%y%m%d")
t["is_fraud"] = 0
t["pattern"] = "genuine"
med = t.groupby("account_id").amount.median()
new = []
for i in rng.choice(len(t), 900, replace=False):
    r = t.iloc[i]
    kind = rng.choice(["spike", "burst", "drain"])
    base = med[r.account_id]
    bal = max(r.balance, base)
    n = {"spike": 1, "burst": int(rng.integers(
        3, 7)), "drain": int(rng.integers(2, 4))}[kind]
    for _ in range(n):
        a = base*rng.uniform(3, 12) if kind == "spike" else base * \
            rng.uniform(.8, 2.5) if kind == "burst" else bal * \
            rng.uniform(.25, .5)
        bal -= a
        new.append((r.account_id, r.date, round(a, 1), round(bal, 1), 1, kind))
t = pd.concat([t, pd.DataFrame(new, columns=t.columns)]).sort_values(
    ["account_id", "date"], kind="stable").reset_index(drop=True)
g = t.groupby("account_id")
prior = (g.amount.cumsum()-t.amount)/g.cumcount().replace(0, np.nan)
X = pd.DataFrame({"amount": np.log1p(t.amount), "ratio": (t.amount/prior).fillna(1),
                  "same_day": t.groupby(["account_id", "date"]).amount.transform("size"),
                  "share": (t.amount/(t.balance+t.amount).abs().clip(lower=1)).clip(0, 5),
                  "gap": g.date.diff().dt.days.fillna(30), "balance": t.balance})
y = t.is_fraud
tr = t.date < "1998-01-01"
te = ~tr
models = {"Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
          "Random forest": RandomForestClassifier(150, min_samples_leaf=3, random_state=40, n_jobs=-1),
          "Gradient boosting": HistGradientBoostingClassifier(learning_rate=.05, random_state=40),
          "Isolation forest": IsolationForest(random_state=40, contamination=float(y[tr].mean()))}
rows = {}
flags = t[te][["account_id", "date", "amount", "pattern", "is_fraud"]].copy()
for name, m in models.items():
    if name == "Isolation forest":
        m.fit(X[tr])
        p = m.predict(X[te]) == -1
        s = -m.score_samples(X[te])
    else:
        m.fit(X[tr], y[tr])
        s = m.predict_proba(X[te])[:, 1]
        p = s >= .5
    rows[name] = {"Precision": precision_score(y[te], p), "Recall": recall_score(
        y[te], p), "F1": f1_score(y[te], p), "PR-AUC": average_precision_score(y[te], s)}
    if name == "Random forest":
        flags["score"] = s.round(3)
res = pd.DataFrame(rows).T.round(3)
res.to_csv("data/fraud_results.csv", index_label="model")
flags[(flags.score >= .5) | (flags.is_fraud == 1)].to_csv(
    "data/fraud_flags.csv", index=False)
print(res)
print("test rows", int(te.sum()), "test fraud", int(
    y[te].sum()), "total injected", int(y.sum()))
