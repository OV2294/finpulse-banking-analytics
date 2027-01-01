from fraud import t, X, y
from sklearn.metrics import f1_score, precision_score, recall_score, average_precision_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")
# %% Monthly models: test on 1998, then forecast 1999
d = pd.read_csv("data/daily.csv", parse_dates=["date"]).set_index("date")
m = d["count"].resample("MS").sum().astype(float)
train, test = m[:"1997"], m["1998":]


def sarima(s, h):
    s = s["1994":]
    f = SARIMAX(np.log(s), order=(1, 1, 1),
                seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    return np.exp(f.forecast(h)), f.aic


def holt(s, h): return np.exp(ExponentialSmoothing(np.log(s), trend="add",
                                                   damped_trend=True, seasonal="add", seasonal_periods=12).fit().forecast(h))


fc = {"SARIMA": sarima(train, 12)[0], "Exponential smoothing": holt(train, 12),
      "Moving average (3 months)": pd.Series(train[-3:].mean(), index=test.index), "Seasonal naive": pd.Series(train[-12:].values, index=test.index)}
mr = pd.DataFrame({k: {"MAE": (v-test).abs().mean(), "RMSE": ((v-test)**2).mean()
                  ** .5, "MAPE": ((v-test).abs()/test).mean()*100} for k, v in fc.items()}).T.round(2)
mr.to_csv("data/monthly_results.csv", index_label="model")
print(mr)
print("SARIMA AIC", sarima(train, 12)[1])
pd.DataFrame({"SARIMA": sarima(m, 12)[0], "Exponential smoothing": holt(
    m, 12)}).round(0).to_csv("data/forecast_monthly.csv", index_label="date")
# %% Daily forecast: next 90 days (recursive random forest)


def feats(s):
    F = pd.DataFrame({f"lag{l}": s.shift(l) for l in (1, 2, 7, 14, 28)})
    for w in (7, 30):
        F[f"roll{w}"] = s.shift(1).rolling(w).mean()
    i = s.index
    F["dow"], F["dom"], F["month"], F["trend"] = i.dayofweek, i.day, i.month, np.arange(
        len(i))
    F["month_end"], F["month_start"] = i.is_month_end.astype(
        int), i.is_month_start.astype(int)
    return F


s = d["count"].astype(float)
F = feats(s).dropna()
rf = RandomForestRegressor(
    300, min_samples_leaf=2, random_state=40, n_jobs=-1).fit(F, np.log1p(s[F.index]))
for day in pd.date_range(s.index[-1]+pd.Timedelta(days=1), periods=90):
    s.loc[day] = np.nan
    s.loc[day] = np.expm1(rf.predict(feats(s).iloc[[-1]])[0])
s.iloc[-90:].round(0).rename("forecast").to_csv(
    "data/forecast_daily.csv", index_label="date")
pd.Series(rf.feature_importances_, index=F.columns, name="importance").sort_values(
    ascending=False).round(3).to_csv("data/importance_forecast.csv", index_label="feature")
# %% Fraud: cross-validation, tuning, threshold, importance, unseen pattern
order = t.date.argsort(kind="stable").values
Xs, ys, ds, ps = X.iloc[order], y.iloc[order], t.date.iloc[order], t.pattern.iloc[order]
tr, val, te, old = ds < "1998-01-01", (ds >= "1997-01-01") & (
    ds < "1998-01-01"), ds >= "1998-01-01", ds < "1997-01-01"


def clf(leaf=3): return RandomForestClassifier(
    60, min_samples_leaf=leaf, random_state=40, n_jobs=-1)


cv = [average_precision_score(ys[tr].iloc[b], clf().fit(Xs[tr].iloc[a], ys[tr].iloc[a]).predict_proba(
    Xs[tr].iloc[b])[:, 1]) for a, b in TimeSeriesSplit(5).split(Xs[tr])]
tune = {l: clf(l).fit(Xs[old], ys[old]).predict_proba(
    Xs[val])[:, 1] for l in (1, 3, 10)}
leaf = max(tune, key=lambda l: average_precision_score(ys[val], tune[l]))
cuts = np.arange(.1, .91, .05)
cut = max(cuts, key=lambda c: f1_score(ys[val], tune[leaf] >= c))
model = clf(leaf).fit(Xs[tr], ys[tr])
p = model.predict_proba(Xs[te])[:, 1]
summary = pd.Series({"CV PR-AUC mean": np.mean(cv), "CV PR-AUC std": np.std(cv), "Chosen min leaf": leaf, "Chosen threshold": cut,
                     "Test precision": precision_score(ys[te], p >= cut), "Test recall": recall_score(ys[te], p >= cut), "Test F1": f1_score(ys[te], p >= cut)}, name="value").round(3)
summary.to_csv("data/fraud_tuning.csv", index_label="measure")
print(summary)
pd.Series(model.feature_importances_, index=X.columns, name="importance").sort_values(
    ascending=False).round(3).to_csv("data/importance_fraud.csv", index_label="feature")
loo = {}
for k in ("spike", "burst", "drain"):
    keep = tr & (ps != k)
    q = clf(leaf).fit(Xs[keep], ys[keep]).predict_proba(
        Xs[te & (ps == k)])[:, 1]
    loo[k] = (q >= cut).mean()
pd.Series(loo, name="recall when unseen").round(3).to_csv(
    "data/unseen_pattern.csv", index_label="pattern")
print(loo)
