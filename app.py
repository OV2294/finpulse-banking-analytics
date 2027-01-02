import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import IsolationForest, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from statsmodels.tsa.seasonal import STL, seasonal_decompose

st.set_page_config(page_title="FinPulse: Banking Transaction Forecasting and Fraud Anomaly Analysis",
                   page_icon="favicon.png", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;700&display=swap');
html,body,.stApp,h1,h2,h3{font-family:Poppins,sans-serif!important}.stApp{background:radial-gradient(420px 420px at 95% 5%,#f4b40055,transparent 70%),radial-gradient(700px 600px at 0% 40%,#2e4a6bcc,transparent 70%),radial-gradient(600px 500px at 80% 85%,#6b8fb366,transparent 70%),#121a2a;background-attachment:fixed;color:#e6ecf4}
header[data-testid="stHeader"]{background:transparent}[data-testid="stDecoration"]{display:none}
[data-testid="stSidebar"]{background:#ffffff0d;backdrop-filter:blur(22px);border-right:1px solid #ffffff2e}
.card,.tbl,.feat,.hero,[data-testid="stPlotlyChart"],.stTabs [data-baseweb="tab-list"]{background:linear-gradient(135deg,#ffffff1f,#ffffff08);backdrop-filter:blur(18px) saturate(160%);-webkit-backdrop-filter:blur(18px) saturate(160%);border:1px solid #ffffff2e;box-shadow:inset 0 1px 0 #ffffff33,0 18px 50px #0006;border-radius:10px}
.hero{display:flex;flex-wrap:wrap;align-items:center;gap:16px;padding:26px}.hero{flex-wrap:nowrap!important}.hero>div{flex:1 1 55%}.hero img{flex:0 1 45%;min-width:0;max-width:420px;height:auto}@media(max-width:700px){.hero{flex-wrap:wrap!important}.hero>div{flex-basis:100%}.hero img{flex-basis:100%}}
.hero h1{font-size:2.5rem;line-height:1.15;margin:12px 0}.hero i{font-style:normal;color:#f4b400}.pill{border:1px solid #f4b400;border-radius:30px;padding:3px 14px;font-size:.8rem}
.feat{display:flex;flex-wrap:wrap;gap:12px 34px;padding:16px 24px;margin-top:14px}.feat div{display:flex;gap:12px;align-items:center}.feat em{font-style:normal;font-size:1.6rem;color:#f4b400}.feat b{display:block}.feat span{font-size:.8rem}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:16px 0}.card{padding:18px 22px}.card b{display:block;font-size:1.7rem;color:#f4b400}.card span{font-size:.8rem}
.stTabs [data-baseweb="tab-list"]{padding:4px 16px}[data-testid="stPlotlyChart"]{padding:8px;overflow:hidden}
.tbl{max-height:380px;overflow:auto;padding:6px 14px;margin-bottom:1rem}.tbl table{width:100%;border-collapse:collapse}
.tbl th,.tbl td{padding:9px;border:0!important;border-bottom:1px solid #ffffff1f!important;text-align:right!important;white-space:nowrap}.tbl th{top:0;backdrop-filter:blur(18px);font-weight:700!important}
@media(max-width:640px){
.block-container{padding:3.5rem .8rem 2rem!important}
.hero{padding:16px;text-align:center}.hero h1{font-size:1.8rem}
.hero img{max-width:260px;margin:auto}
.feat{flex-direction:column;padding:14px}
.cards{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}
.card{padding:12px}.card b{font-size:1.15rem;overflow-wrap:anywhere}
.stTabs [data-baseweb="tab-list"]{overflow-x:auto;padding:4px 10px;gap:14px}
.tbl{padding:4px 8px}.tbl th,.tbl td{padding:6px;font-size:.74rem}
h2,h3{font-size:1.15rem!important}
}
</style>""", unsafe_allow_html=True)


@st.cache_data
def read(src):
    return pd.read_csv(src, sep=None, engine="python") if src != "data/trans.asc" else pd.read_csv(src, sep=";", low_memory=False)


@st.cache_data
def prepare(raw, dc, ac, fmt):
    dates = pd.to_datetime(raw[dc].astype(str), format=fmt, errors="coerce")
    t = pd.DataFrame({"date": dates.dt.normalize(), "amount": pd.to_numeric(
        raw[ac], errors="coerce")}).dropna()
    if fmt == "%y%m%d":
        t = t[t.amount > 0]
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
    f.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    margin=dict(t=50, b=20, l=20, r=20), colorway=["#6b8fb3", "#f4b400", "#ff5a5a", "#e6ecf4"])
    f.update_layout(legend=dict(orientation="h", y=-0.25, x=0, title_text=""))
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

source = "your uploaded dataset" if up else "a Czech bank (Berka, PKDD’99), in CZK"
st.markdown(f'''<div class="hero"><div><span class="pill">Banking analytics</span><h1>FinPulse<br><i>Spot the unusual.</i></h1>Transaction forecasting and fraud anomaly analysis of {source}.</div><img src="data:image/svg+xml;base64,PHN2ZyB4bWxucz0naHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmcnIHZpZXdCb3g9JzAgMCA2MDAgNDIwJz48ZGVmcz48bGluZWFyR3JhZGllbnQgaWQ9J2cnIHgxPScwJyB5MT0nMCcgeDI9JzAnIHkyPScxJz48c3RvcCBzdG9wLWNvbG9yPScjZmZlM2EwJy8+PHN0b3Agb2Zmc2V0PScxJyBzdG9wLWNvbG9yPScjZDk5MjJiJy8+PC9saW5lYXJHcmFkaWVudD48L2RlZnM+PGVsbGlwc2UgY3g9JzMxMCcgY3k9JzM3MCcgcng9JzI5MCcgcnk9JzI2JyBmaWxsPScjMGIxNDI0Jy8+PHBhdGggZD0nTTkwIDE1MEwzOTAgOTBsMTcwIDU1djI1SDkweicgZmlsbD0nIzNkNWE4MCcvPjxwYXRoIGQ9J00xMDAgMTcwaDQ1MHYxOTBIMTAweicgZmlsbD0nIzI0M2I1YycvPjxyZWN0IHg9JzExNScgeT0nMTg1JyB3aWR0aD0nNDAnIGhlaWdodD0nNjInIGZpbGw9J3VybCgjZyknIG9wYWNpdHk9JzEuMDAnLz48cGF0aCBkPSdNMTM1IDE4NXY2Micgc3Ryb2tlPScjMjQzYjVjJyBzdHJva2Utd2lkdGg9JzMnLz48cmVjdCB4PScxNjMnIHk9JzE4NScgd2lkdGg9JzQwJyBoZWlnaHQ9JzYyJyBmaWxsPSd1cmwoI2cpJyBvcGFjaXR5PScwLjg1Jy8+PHBhdGggZD0nTTE4MyAxODV2NjInIHN0cm9rZT0nIzI0M2I1Yycgc3Ryb2tlLXdpZHRoPSczJy8+PHJlY3QgeD0nMjExJyB5PScxODUnIHdpZHRoPSc0MCcgaGVpZ2h0PSc2MicgZmlsbD0ndXJsKCNnKScgb3BhY2l0eT0nMC43MCcvPjxwYXRoIGQ9J00yMzEgMTg1djYyJyBzdHJva2U9JyMyNDNiNWMnIHN0cm9rZS13aWR0aD0nMycvPjxyZWN0IHg9JzI1OScgeT0nMTg1JyB3aWR0aD0nNDAnIGhlaWdodD0nNjInIGZpbGw9J3VybCgjZyknIG9wYWNpdHk9JzEuMDAnLz48cGF0aCBkPSdNMjc5IDE4NXY2Micgc3Ryb2tlPScjMjQzYjVjJyBzdHJva2Utd2lkdGg9JzMnLz48cmVjdCB4PSczMDcnIHk9JzE4NScgd2lkdGg9JzQwJyBoZWlnaHQ9JzYyJyBmaWxsPSd1cmwoI2cpJyBvcGFjaXR5PScwLjg1Jy8+PHBhdGggZD0nTTMyNyAxODV2NjInIHN0cm9rZT0nIzI0M2I1Yycgc3Ryb2tlLXdpZHRoPSczJy8+PHJlY3QgeD0nMzU1JyB5PScxODUnIHdpZHRoPSc0MCcgaGVpZ2h0PSc2MicgZmlsbD0ndXJsKCNnKScgb3BhY2l0eT0nMC43MCcvPjxwYXRoIGQ9J00zNzUgMTg1djYyJyBzdHJva2U9JyMyNDNiNWMnIHN0cm9rZS13aWR0aD0nMycvPjxyZWN0IHg9JzQwMycgeT0nMTg1JyB3aWR0aD0nNDAnIGhlaWdodD0nNjInIGZpbGw9J3VybCgjZyknIG9wYWNpdHk9JzEuMDAnLz48cGF0aCBkPSdNNDIzIDE4NXY2Micgc3Ryb2tlPScjMjQzYjVjJyBzdHJva2Utd2lkdGg9JzMnLz48cmVjdCB4PSc0NTEnIHk9JzE4NScgd2lkdGg9JzQwJyBoZWlnaHQ9JzYyJyBmaWxsPSd1cmwoI2cpJyBvcGFjaXR5PScwLjg1Jy8+PHBhdGggZD0nTTQ3MSAxODV2NjInIHN0cm9rZT0nIzI0M2I1Yycgc3Ryb2tlLXdpZHRoPSczJy8+PHJlY3QgeD0nNDk5JyB5PScxODUnIHdpZHRoPSc0MCcgaGVpZ2h0PSc2MicgZmlsbD0ndXJsKCNnKScgb3BhY2l0eT0nMC43MCcvPjxwYXRoIGQ9J001MTkgMTg1djYyJyBzdHJva2U9JyMyNDNiNWMnIHN0cm9rZS13aWR0aD0nMycvPjxyZWN0IHg9JzExNScgeT0nMjY4JyB3aWR0aD0nNDAnIGhlaWdodD0nOTAnIGZpbGw9J3VybCgjZyknIG9wYWNpdHk9JzAuODUnLz48cGF0aCBkPSdNMTM1IDI2OHY5MCcgc3Ryb2tlPScjMjQzYjVjJyBzdHJva2Utd2lkdGg9JzMnLz48cmVjdCB4PScxNjMnIHk9JzI2OCcgd2lkdGg9JzQwJyBoZWlnaHQ9JzkwJyBmaWxsPSd1cmwoI2cpJyBvcGFjaXR5PScwLjcwJy8+PHBhdGggZD0nTTE4MyAyNjh2OTAnIHN0cm9rZT0nIzI0M2I1Yycgc3Ryb2tlLXdpZHRoPSczJy8+PHJlY3QgeD0nMjExJyB5PScyNjgnIHdpZHRoPSc0MCcgaGVpZ2h0PSc5MCcgZmlsbD0ndXJsKCNnKScgb3BhY2l0eT0nMS4wMCcvPjxwYXRoIGQ9J00yMzEgMjY4djkwJyBzdHJva2U9JyMyNDNiNWMnIHN0cm9rZS13aWR0aD0nMycvPjxyZWN0IHg9JzI1OScgeT0nMjY4JyB3aWR0aD0nNDAnIGhlaWdodD0nOTAnIGZpbGw9J3VybCgjZyknIG9wYWNpdHk9JzAuODUnLz48cGF0aCBkPSdNMjc5IDI2OHY5MCcgc3Ryb2tlPScjMjQzYjVjJyBzdHJva2Utd2lkdGg9JzMnLz48cmVjdCB4PSczMDcnIHk9JzI2OCcgd2lkdGg9JzQwJyBoZWlnaHQ9JzkwJyBmaWxsPSd1cmwoI2cpJyBvcGFjaXR5PScwLjcwJy8+PHBhdGggZD0nTTMyNyAyNjh2OTAnIHN0cm9rZT0nIzI0M2I1Yycgc3Ryb2tlLXdpZHRoPSczJy8+PHJlY3QgeD0nMzU1JyB5PScyNjgnIHdpZHRoPSc0MCcgaGVpZ2h0PSc5MCcgZmlsbD0ndXJsKCNnKScgb3BhY2l0eT0nMS4wMCcvPjxwYXRoIGQ9J00zNzUgMjY4djkwJyBzdHJva2U9JyMyNDNiNWMnIHN0cm9rZS13aWR0aD0nMycvPjxyZWN0IHg9JzQwMycgeT0nMjY4JyB3aWR0aD0nNDAnIGhlaWdodD0nOTAnIGZpbGw9J3VybCgjZyknIG9wYWNpdHk9JzAuODUnLz48cGF0aCBkPSdNNDIzIDI2OHY5MCcgc3Ryb2tlPScjMjQzYjVjJyBzdHJva2Utd2lkdGg9JzMnLz48cmVjdCB4PSc0NTEnIHk9JzI2OCcgd2lkdGg9JzQwJyBoZWlnaHQ9JzkwJyBmaWxsPSd1cmwoI2cpJyBvcGFjaXR5PScwLjcwJy8+PHBhdGggZD0nTTQ3MSAyNjh2OTAnIHN0cm9rZT0nIzI0M2I1Yycgc3Ryb2tlLXdpZHRoPSczJy8+PHJlY3QgeD0nNDk5JyB5PScyNjgnIHdpZHRoPSc0MCcgaGVpZ2h0PSc5MCcgZmlsbD0ndXJsKCNnKScgb3BhY2l0eT0nMS4wMCcvPjxwYXRoIGQ9J001MTkgMjY4djkwJyBzdHJva2U9JyMyNDNiNWMnIHN0cm9rZS13aWR0aD0nMycvPjxyZWN0IHg9JzkwJyB5PScyNTInIHdpZHRoPSc0NzAnIGhlaWdodD0nMTInIGZpbGw9JyM2YjhmYjMnLz48cmVjdCB4PScyODUnIHk9JzI5MCcgd2lkdGg9JzcwJyBoZWlnaHQ9JzcwJyBmaWxsPScjMWExYTFhJyBzdHJva2U9JyNmNGI0MDAnIHN0cm9rZS13aWR0aD0nNCcvPjx0ZXh0IHg9JzMyMCcgeT0nMTQ1JyB0ZXh0LWFuY2hvcj0nbWlkZGxlJyBmb250LWZhbWlseT0nQXJpYWwnIGZvbnQtd2VpZ2h0PSc4MDAnIGZvbnQtc2l6ZT0nMzQnIGZpbGw9JyNmNGI0MDAnPkJBTks8L3RleHQ+PGcgdHJhbnNmb3JtPSd0cmFuc2xhdGUoNTUgMzYwKSBzY2FsZSgxKScgZmlsbD0nIzEyMjgzYSc+PHBhdGggZD0nTS00IDB2LTUwaDhWMCcvPjxjaXJjbGUgY3k9Jy03NScgcj0nMzgnLz48Y2lyY2xlIGN4PScxOCcgY3k9Jy01NScgcj0nMjQnLz48L2c+PGcgdHJhbnNmb3JtPSd0cmFuc2xhdGUoODUgMzYwKSBzY2FsZSgwLjcpJyBmaWxsPScjMTIyODNhJz48cGF0aCBkPSdNLTQgMHYtNTBoOFYwJy8+PGNpcmNsZSBjeT0nLTc1JyByPSczOCcvPjxjaXJjbGUgY3g9JzE4JyBjeT0nLTU1JyByPScyNCcvPjwvZz48ZyB0cmFuc2Zvcm09J3RyYW5zbGF0ZSg1NzUgMzYwKSBzY2FsZSgwLjg1KScgZmlsbD0nIzEyMjgzYSc+PHBhdGggZD0nTS00IDB2LTUwaDhWMCcvPjxjaXJjbGUgY3k9Jy03NScgcj0nMzgnLz48Y2lyY2xlIGN4PScxOCcgY3k9Jy01NScgcj0nMjQnLz48L2c+PHBhdGggZD0nTTEzMCAzNzhoMTIwTTMzMCAzODZoMTcwTTIwMCAzOTZoOTAnIHN0cm9rZT0nI2Y0YjQwMCcgc3Ryb2tlLXdpZHRoPSczJyBvcGFjaXR5PScuNScvPjwvc3ZnPg==" alt="Bank building at dusk"></div><div class="feat"><div><em>◆</em><span><b>Forecasting</b>Daily and monthly models</span></div><div><em>⚡</em><span><b>Anomaly detection</b>Unusual days flagged</span></div><div><em>♥</em><span><b>Fraud study</b>Tested on simulated cases</span></div></div>''', unsafe_allow_html=True)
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
                  marker=dict(color="#ff5a5a", size=11), customdata=marked.values, hovertemplate="%{x|%b %Y}<br>Anomaly days: %{customdata}<extra></extra>")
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
        cut = st.slider("Alert threshold (random forest score)", .5, .95, .5)
        al = fl[fl.score >= cut]
        n = int(al.is_fraud.sum())
        precision = f"{n/len(al):.1%}" if len(al) else "–"
        k = [("Alerts raised", f"{len(al):,}"),
             ("Simulated fraud caught",
              f"{n:,} of {int(fl.is_fraud.sum()):,}"),
             ("False alarms", f"{len(al)-n:,}"),
             ("Precision at this score", precision)]
        st.markdown('<div class="cards">'+"".join(
            f'<div class="card"><span>{a}</span><b>{b}</b></div>' for a, b in k)+'</div>',
            unsafe_allow_html=True)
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
