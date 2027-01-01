# %% Load (Berka / PKDD'99: real anonymised Czech bank transactions)
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error as mae, mean_squared_error as mse, mean_absolute_percentage_error as mape
raw = pd.read_csv("data/trans.asc", sep=";", low_memory=False)
# %% Cleaning
df = raw.replace(r"^\s*$", np.nan, regex=True)
missing = (df.isna().mean()*100).round(1)
df = df.drop_duplicates("trans_id")
df["date"] = pd.to_datetime(df.date.astype(str).str.zfill(6), format="%y%m%d")
df["flow"] = np.where(df.type.eq("PRIJEM"), "credit", "debit")
df["operation"] = df.operation.map({"VKLAD": "Cash deposit", "VYBER": "Cash withdrawal", "VYBER KARTOU": "Card withdrawal",
                                    "PREVOD Z UCTU": "Transfer in", "PREVOD NA UCET": "Transfer out"}).fillna("Interest / other")
df = df[df.amount > 0]
print("missing %\n", missing[missing > 0], "\nrows", len(raw), "->", len(df))
# %% Daily series and feature engineering
d = df.groupby("date").agg(count=("amount", "size"), value=("amount", "sum"), mean_amt=("amount", "mean"),
                           debit_share=("flow", lambda s: (s == "debit").mean())).asfreq("D")
d[["count", "value", "mean_amt", "debit_share"]] = d[[
    "count", "value", "mean_amt", "debit_share"]].fillna(0)
X = pd.DataFrame(index=d.index)
for l in (1, 2, 7, 14, 28):
    X[f"lag{l}"] = d["count"].shift(l)
for w in (7, 30):
    X[f"roll{w}"] = d["count"].shift(1).rolling(w).mean()
i = d.index
X["dow"], X["dom"], X["month"], X["trend"] = i.dayofweek, i.day, i.month, np.arange(
    len(i))
X["month_end"], X["month_start"] = i.is_month_end.astype(
    int), i.is_month_start.astype(int)
X = X.dropna()
y = d["count"].loc[X.index]
# %% Model comparison (one-day-ahead, test = 1998, log target)
tr = X.index < "1998-01-01"
models = {"Ridge regression": make_pipeline(StandardScaler(), Ridge()),
          "Random forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=40, n_jobs=-1),
          "Gradient boosting": HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, random_state=40)}


def score(t, p): return dict(MAE=mae(t, p), RMSE=mse(t, p)**.5,
                             MAPE=mape(np.maximum(t, 1), np.maximum(p, 1))*100)


preds = pd.DataFrame({"Actual": y[~tr], "Seasonal naive": X.lag7[~tr]})
rows = {"Seasonal naive": score(y[~tr], X.lag7[~tr])}
for name, m in models.items():
    cv = [mae(y[tr].iloc[b], np.expm1(m.fit(X[tr].iloc[a], np.log1p(y[tr].iloc[a])).predict(X[tr].iloc[b])))
          for a, b in TimeSeriesSplit(5).split(X[tr])]
    preds[name] = np.expm1(m.fit(X[tr], np.log1p(y[tr])).predict(X[~tr]))
    rows[name] = dict(score(y[~tr], preds[name]), CV_MAE=np.mean(cv))
results = pd.DataFrame(rows).T.round(2)
print(results)
# %% Anomaly detection (unsupervised: the data has no fraud labels)
A = pd.DataFrame({k: np.log1p(d[k]) for k in ("count", "value", "mean_amt")})
A = (A - A.groupby([i.day.isin([1, 28, 29, 30, 31]), i.dayofweek]
                   ).transform("median")).assign(debit=d.debit_share)
d["anomaly"] = False  # 1993 is skipped: the data is still starting up
d.loc["1994":, "anomaly"] = IsolationForest(
    contamination=.02, random_state=40).fit_predict(A.loc["1994":]) == -1
print("anomaly days", int(d.anomaly.sum()), "of", len(
    d), d.index.min().date(), d.index.max().date())
# %% Export for dashboards
d.to_csv("data/daily.csv")
preds.to_csv("data/predictions.csv")
results.to_csv("data/model_results.csv")
df.groupby(["date", "operation", "flow"]).amount.agg(["size", "sum"]
                                                     ).reset_index().to_csv("data/daily_by_operation.csv", index=False)
