import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from statsmodels.tsa.seasonal import STL, seasonal_decompose

st.set_page_config(page_title="FinPulse: Banking Transaction Forecasting and Fraud Anomaly Analysis",
                   page_icon="💠", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500&family=Manrope:wght@300;600;800&display=swap');
html,body,.stApp{font-family:Manrope,sans-serif}
.stApp{background:linear-gradient(#ffffff07 1px,transparent 1px) 0 0/100% 44px,linear-gradient(90deg,#ffffff05 1px,transparent 1px) 0 0/88px 100%,radial-gradient(circle at 80% 0,#0f3a4a,transparent 55%),#06131f}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stDecoration"]{display:none}
[data-testid="stSidebar"]{background:#081b29;border-right:1px solid #e8c26844}
.hero h1{font-size:3rem;font-weight:800;margin:0;color:#e8c268}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:18px 0}
.card,.tbl{background:#0b2233cc;border:1px solid #e8c26844;border-radius:10px}
.card{padding:18px 22px;border-top:3px solid #e8c268}.card b{display:block;font:500 1.6rem 'IBM Plex Mono',monospace;color:#7fe3c8}.card span{opacity:.75;font-size:.8rem}
.tbl{max-height:380px;overflow:auto;padding:6px 14px}.tbl table{width:100%;border-collapse:collapse}
.tbl th,.tbl td{padding:9px;border:0!important;border-bottom:1px solid #ffffff18!important;text-align:right!important;white-space:nowrap}
.tbl th{position:sticky;top:0;background:#0b2233;font-weight:800!important;color:#e8c268}
</style>""", unsafe_allow_html=True)


@st.cache_data
def read(src):
    return pd.read_csv(src, sep=None, engine="python") if src != "data/trans.asc" else pd.read_csv(src, sep=";", low_memory=False)


@st.cache_data
def prepare(raw, dc, ac, fmt):
    dates = pd.to_datetime(raw[dc].astype(str), format=fmt, errors="coerce")
    t = pd.DataFrame({"date": dates.dt.normalize(), "amount": pd.to_numeric(
        raw[ac], errors="coerce")}).dropna()
    d = t.groupby("date").amount.agg(count="size", value="sum",
                                     mean="mean").asfreq("D").fillna(0)
    if len(d) >= 60:
        A = np.log1p(d)
        A = A - A.groupby(d.index.dayofweek).transform("median")
        start = "1994-01-01" if fmt == "%y%m%d" else d.index.min()
        d["anomaly"] = False
        if len(A.loc[start:]):
            d.loc[start:, "anomaly"] = IsolationForest(
                contamination=.02, random_state=40).fit_predict(A.loc[start:]) == -1
    return d


@st.cache_data(show_spinner="Training models…")
def compare(d):
    y = d["count"]
    X = pd.DataFrame({f"lag{l}": y.shift(l) for l in (1, 7, 14, 28)})
    X["roll7"] = y.shift(1).rolling(7).mean()
    X["dow"], X["dom"], X["month"] = d.index.dayofweek, d.index.day, d.index.month
    X["month_end"] = d.index.is_month_end.astype(int)
    X = X.dropna()
    y = y.loc[X.index]
    n = int(len(X)*.8)
    preds = pd.DataFrame({"Actual": y[n:]})
    rows = {}
    for name, m in [("Ridge", Ridge()), ("Random forest", RandomForestRegressor(200, min_samples_leaf=2, random_state=40)),
                    ("Gradient boosting", HistGradientBoostingRegressor(learning_rate=.05, random_state=40))]:
        preds[name] = np.expm1(m.fit(X[:n], np.log1p(y[:n])).predict(X[n:]))
        e = preds[name]-y[n:]
        rows[name] = {"MAE": e.abs().mean(), "RMSE": (e**2).mean()**.5}
    return pd.DataFrame(rows).T.round(2), preds


def table(t, title, note=""):
    st.subheader(title)
    if note:
        st.markdown(note)
    t = t.copy()
    if isinstance(t.index, pd.DatetimeIndex):
        t.index = t.index.strftime("%d %b %Y")
        t.index.name = "date"
    if t.index.name or not isinstance(t.index, pd.RangeIndex):
        t = t.reset_index()
    for c in t.select_dtypes("float"):
        dec = 3 if t[c].abs().max(
        ) <= 1 else 0 if t[c].abs().max() >= 1000 else 2
        t[c] = t[c].map(f"{{:,.{dec}f}}".format)
    t.columns = [str(c).replace("_", " ").title() for c in t.columns]
    st.markdown(
        f'<div class="tbl">{t.to_html(index=False, border=0)}</div>', unsafe_allow_html=True)


def show(f):
    f.update_layout(template="plotly_dark", paper_bgcolor="rgba(255,255,255,.04)", plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=50, b=20, l=20, r=20), colorway=["#1fb6a6", "#e8c268", "#ff6b6b", "#7fe3c8"])
    st.plotly_chart(f, width="stretch")


st.sidebar.header("Data source")
up = st.sidebar.file_uploader(
    "Load another dataset", type=["csv", "txt", "asc"])
raw = read(up if up else "data/trans.asc")
cols = list(raw.columns)
if up:
    dc = st.sidebar.selectbox("Date column", cols)
    ac = st.sidebar.selectbox("Amount column", cols, index=min(1, len(cols)-1))
    fmt = st.sidebar.text_input("Date format (e.g. %d-%m-%Y)", "") or None
else:
    dc, ac, fmt = "date", "amount", "%y%m%d"
d = prepare(raw, dc, ac, fmt)
if len(d) < 60:
    st.error(
        "Need at least 60 days of valid dates and amounts. Check the column choices.")
    st.stop()
r = st.sidebar.date_input(
    "Date range", (d.index.min(), d.index.max()), d.index.min(), d.index.max())
if len(r) == 2:
    d = d.loc[str(r[0]):str(r[1])]
if len(d) < 60:
    st.warning("Pick a range of at least 60 days.")
    st.stop()

st.markdown(
    f'<div class="hero"><h1>FinPulse: Banking Transaction Forecasting and Fraud Anomaly Analysis</h1>{"Your dataset" if up else "Czech bank transactions (Berka, PKDD’99), in CZK"}</div>', unsafe_allow_html=True)
k = [("Transactions", f"{d['count'].sum():,.0f}"), ("Total value", f"{d.value.sum()/1e6:,.1f} M"),
     ("Busiest day", f"{d['count'].max():,.0f}"), ("Anomaly days", int(d.anomaly.sum()))]
st.markdown('<div class="cards">'+"".join(
    f'<div class="card"><span>{a}</span><b>{b}</b></div>' for a, b in k)+'</div>', unsafe_allow_html=True)

a, b, c, e, g, h = st.tabs(
    ["Overview", "Anomalies", "Decomposition", "Models", "Fraud", "Forecast"])
m = d[["count", "value"]].resample("MS").sum()
with a:
    show(px.area(m, y="value", title="Monthly value"))
    show(px.bar(d.groupby(d.index.day_name())["count"].mean(
    ), title="Average daily transactions by weekday"))
    show(px.bar(d.groupby(d.index.month)["count"].mean(
    ), title="Average daily transactions by month"))
with b:
    x = d[d.anomaly]
    hits = d.anomaly.astype(int).resample("MS").sum()
    f = go.Figure(go.Scatter(x=m.index, y=m.value, name="Monthly value"))
    marked = hits[hits > 0]
    f.add_scatter(x=marked.index, y=m.value.loc[marked.index], mode="markers", name="Month with anomaly days",
                  marker=dict(color="#ff6b6b", size=11), customdata=marked.values, hovertemplate="%{x|%b %Y}<br>Anomaly days: %{customdata}<extra></extra>")
    f.update_layout(title="Monthly value and anomalies")
    show(f)
    table(x.drop(columns="anomaly").sort_values(
        "value").round(2), "Unusual days")
with c:
    kind = st.radio(
        "Model", ["additive", "multiplicative", "STL"], horizontal=True)
    s = m["count"]

    if len(s) < 24 or (kind == "multiplicative" and (s <= 0).any()):
        st.info("Needs 24+ months (all above zero for multiplicative).")
    else:
        z = STL(s, period=12, robust=True).fit(
        ) if kind == "STL" else seasonal_decompose(s, model=kind, period=12)
        for n, head in [("trend", "Trend"),
                        ("seasonal", "Seasonal"),
                        ("resid", "Residual")]:
            show(px.line(getattr(z, n), title=head,
                 height=250).update_layout(showlegend=False))
with e:
    res, preds = compare(d[["count"]])
    table(res, "Model errors")
    show(px.line(preds, title="Last 20% of days: actual vs predicted"))
with g:
    if up:
        st.info("The fraud study applies to the built-in dataset only.")
    else:
        st.caption(
            "SIMULATED fraud injected into a copy of the real debits · test year 1998")
        fr = pd.read_csv("data/fraud_results.csv", index_col=0)
        table(fr, "Fraud model scores")
        show(px.bar(fr, barmode="group"))
        fl = pd.read_csv("data/fraud_flags.csv")
        st.subheader("Alert threshold")
        cut = st.slider("Alert threshold (random forest score)", .05, .95, .5)
        al = fl[fl.score >= cut]
        n = int(al.is_fraud.sum())
        st.caption(
            f"{len(al):,} alerts: {n:,} simulated fraud and {len(al)-n:,} false alarms.")
        table(al.nlargest(500, "score"), "Top 500 alerts")
with h:
    if up:
        st.info("Forecasts are prepared for the built-in dataset only.")
    else:
        def csv(n): return pd.read_csv(f"data/{n}.csv", index_col=0)
        show(px.line(csv("forecast_daily"), title="Next 90 days: daily transactions"))
        show(px.line(csv("forecast_monthly"), title="Next 12 months"))
        table(csv("monthly_results"), "Monthly model comparison (1998 test)")
        table(csv("importance_forecast"), "Forecast feature importance")
