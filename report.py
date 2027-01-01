import matplotlib.pyplot as plt
from docx.oxml import OxmlElement
from docx.shared import Pt, Inches
from docx import Document
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose, STL
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
d = pd.read_csv("data/daily.csv", parse_dates=["date"]).set_index("date")
R = pd.read_csv("data/model_results.csv", index_col=0)
F = pd.read_csv("data/fraud_results.csv", index_col=0)
P = pd.read_csv("data/predictions.csv", parse_dates=["date"]).set_index("date")
m = d["count"].resample("MS").sum().astype(float)
yr = d["count"].resample("YS").sum()
mon = m.groupby(m.index.month).mean()
dec = {k: seasonal_decompose(m, model=k, period=12)
       for k in ("additive", "multiplicative")}
stl = STL(np.log(m), period=12, robust=True).fit()
err = {k: float(np.sqrt((((m - (r.trend+r.seasonal if k == "additive" else r.trend *
                r.seasonal)).dropna())**2).mean())) for k, r in dec.items()}
best = min(err, key=err.get)
p0, p1 = adfuller(m)[1], adfuller(np.log(m).diff().dropna())[1]
z = (stl.resid-stl.resid.median()) / \
    ((stl.resid-stl.resid.median()).abs().median()*1.4826)
odd = m[z.abs() > 3.5]
doc = Document()
st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(12)
st.paragraph_format.line_spacing = 1.5


def H(t, new=True):
    if new:
        doc.add_page_break()
    doc.add_heading(t, 1)


def S(t): doc.add_heading(t, 2)


def T(*ps):
    for p in ps:
        doc.add_paragraph(p)


def table(df):
    x = df.reset_index()
    tb = doc.add_table(rows=1, cols=x.shape[1])
    tb.style = "Light Grid Accent 1"
    wide = [1.6]+[4.4/(x.shape[1]-1)]*(x.shape[1] -
                                       1) if x.shape[1] > 2 else [1.8, 4.2]

    def put(cell, v, i):
        cell.width = Inches(wide[i])
        cell.text = v
        p = cell.paragraphs[0]
        p.paragraph_format.line_spacing = 1
        p.paragraph_format.space_after = 0
        p.alignment = 2 if i and v[:1].isdigit() else 0
        for q in p.runs:
            q.font.size = Pt(10)
    for i, v in enumerate(x.columns):
        put(tb.rows[0].cells[i], str(v).replace("_", " ").title(), i)
    tb.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for row in x.itertuples(index=False):
        for i, (c, v) in enumerate(zip(tb.add_row().cells, row)):
            put(c, f"{v:,.3f}".rstrip("0").rstrip(".")
                if isinstance(v, float) else str(v), i)
    doc.add_paragraph()


n = [0]


def fig(draw, cap, h=4.2):
    n[0] += 1
    f = plt.figure(figsize=(8, h))
    draw()
    plt.tight_layout()
    path = f"report/fig/{n[0]}.png"
    plt.savefig(path, dpi=150)
    plt.close("all")
    doc.add_picture(path, width=Inches(6))
    doc.add_paragraph(f"Figure {n[0]}. {cap}", style="Caption")


def decomp(r):
    for i, k in enumerate(("observed", "trend", "seasonal", "resid")):
        plt.subplot(4, 1, i+1)
        plt.plot(getattr(r, k))
        plt.ylabel(k)


doc.add_heading("Banking Transaction Pattern and Fraud Anomaly Analysis", 0)
T("Time-Series & Forecasting Analytics (26PMDS203)", "MSc Data Science, Semester II",
  "KES Shroff College, Mumbai", "Name: ______________     Roll No.: 40", "Academic year 2026-27")
H("Abstract")
T(f"This report studies {d['count'].sum():,.0f} anonymised transactions of a Czech bank between {d.index.min():%B %Y} and {d.index.max():%B %Y}. The data is cleaned, aggregated into daily and monthly series, decomposed into components and used to train forecasting models. Because the source has no fraud labels, a separate copy of the debit transactions is augmented with simulated fraud to compare detection models. The best forecasting model by test error is {R.MAE.idxmin()} and the best detector by F1 score is {F.F1.idxmax()}. Detection scores describe simulated patterns only and are not evidence of performance on real fraud.")
H("1. Introduction and problem definition")
T("Banks record every movement of money with a date. Read in time order, these records show growth in business, calendar routines such as salary and interest dates, and days that break the routine. Understanding the routine matters operationally, because staffing, cash provisioning and system capacity depend on expected load. It also matters for risk, because unusual behaviour can only be recognised against a model of usual behaviour.",
  "The problem has three parts. First, describe the trend, seasonal, cyclical and irregular behaviour of transaction volume. Second, forecast the number of transactions one day ahead. Third, detect suspicious debit transactions.")
S("Objectives")
for o in ["Clean and preprocess a real multi-year banking dataset.", "Compare additive, multiplicative and STL decomposition.", "Test stationarity and study autocorrelation.", "Engineer time-based features and compare machine learning models.", "Evaluate anomaly and fraud detection honestly, stating limitations."]:
    doc.add_paragraph(o, style="List Bullet")
H("2. Dataset description and source")
T("The data is the financial dataset of the PKDD'99 Discovery Challenge, prepared by Petr Berka and Marta Sochorova. It holds real, anonymised records of a Czech bank. This project uses the transaction table, obtained from the public ldaniel/R_Bank_Berka repository on GitHub. Amounts are in Czech koruna. The records carry a date but no clock time.")
table(pd.DataFrame({"Meaning": ["Transaction id", "Account id", "Date (YYMMDD)", "Credit or withdrawal", "Mode of transaction", "Amount", "Balance afterwards", "Purpose code",
      "Partner bank", "Partner account"]}, index=pd.Index(["trans_id", "account_id", "date", "type", "operation", "amount", "balance", "k_symbol", "bank", "account"], name="Column")))
H("3. Data preprocessing")
T("Blank strings were converted to missing values, duplicate transaction ids were removed, dates were parsed, operation codes were translated into English and rows with a non-positive amount were dropped. Missing operation, purpose, partner bank and partner account values are structural: for example, a cash transaction has no partner bank. They were therefore not imputed with invented values; a missing operation was labelled as interest or other. The series was placed on a complete daily calendar, and days without any record were set to zero.")
S("Descriptive statistics of the daily series")
table(d[["count", "value", "mean_amt", "debit_share"]
        ].describe().round(2).rename_axis("statistic"))
S("Outliers")
T("Large daily counts are mostly calendar events rather than errors, so they were kept. Removing them would erase the pattern that the forecasting models need to learn. Ratios and counts are on very different scales, which is why scaling is applied inside the linear model pipeline and a logarithm is applied to the forecasting target.")
H("4. Exploratory analysis and visualisation")
fig(lambda: plt.plot(d["count"], lw=.6), "Daily transaction count")
T(f"The daily plot shows rising volume and sharp recurring spikes. The busiest day had {d['count'].max():,.0f} transactions, against a median of {d['count'].median():,.0f}.")
fig(lambda: plt.plot(d.value/1e6, lw=.6, color="purple"),
    "Daily transaction value (million CZK)")
fig(lambda: plt.hist(d["count"], bins=60), "Distribution of daily counts")
fig(lambda: d.groupby(d.index.day)["count"].mean(
).plot.bar(), "Average count by day of month")
fig(lambda: d.groupby(d.index.dayofweek)["count"].mean(
).plot.bar(), "Average count by weekday (0 = Monday)")
S("Effect of the log transformation")


def beforeafter():
    for i, (v, n) in enumerate([(m, "Original monthly counts"), (np.log(m), "Log of monthly counts")]):
        plt.subplot(2, 1, i+1)
        plt.plot(v)
        plt.title(n)


fig(beforeafter, "Monthly counts before and after the log transformation", 5)
a, b = m["1994"].std(), m["1998"].std()
la, lb = np.log(m["1994"]).std(), np.log(m["1998"]).std()
T(f"The logarithm compresses large values, so that equal vertical distances represent equal percentage changes. The standard deviation of monthly counts was {a:,.0f} in 1994 and {b:,.0f} in 1998, a ratio of {b/a:.1f}. On the log scale the values are {la:.3f} and {lb:.3f}, a ratio of {lb/la:.1f}. Variation is therefore much more comparable across years, which suits decomposition and statistical models. The very low first months of 1993 still stand out.")
H("5. Trend analysis")
fig(lambda: (plt.plot(m, label="Monthly"), plt.plot(m.rolling(12).mean(),
    label="12-month mean"), plt.legend()), "Monthly count and rolling mean")
T(f"Annual volume moved from {yr.iloc[0]:,.0f} transactions in {yr.index[0].year} to {yr.iloc[-1]:,.0f} in {yr.index[-1].year}. A straight line fitted to the monthly series has a slope of {np.polyfit(range(len(m)), m, 1)[0]:,.0f} transactions per month. The growth probably reflects the opening of new accounts, but this is a suspicion that was not tested here.")
table(yr.rename("transactions").to_frame().set_index(
    yr.index.year).rename_axis("year"))
H("6. Seasonal analysis")
fig(lambda: mon.plot.bar(), "Average monthly volume by calendar month")
fig(lambda: [plt.plot(g.index.month, g.values, label=y) for y, g in m.groupby(
    m.index.year)] and plt.legend(), "Year-over-year seasonal plot")
T(f"On average, month {mon.idxmax()} is the busiest and month {mon.idxmin()} the quietest. Averages over calendar months mix seasonality with growth, so the year-over-year plot should be read together with them. A pattern is treated as seasonal only if it recurs in most years.")
S("Cyclical analysis")
T("A cycle is a rise and fall without a fixed period, usually lasting several years. Six years of data are too short to separate a business cycle from the trend with confidence. Any bend in the trend component is therefore described as a possible fluctuation and not as an established cycle. Economic conditions in the Czech Republic during the late 1990s are a candidate explanation, which would need external data to test.")
S("Possible external explanations")
T("The largest irregular values are in 1993 and early 1994, when the number of transactions rose from 177 in January 1993 to several thousand a month. The most likely explanation is that accounts were still being added to the data, so these values should not be read as economic shocks.",
  "Positive irregular values also appear in November and December 1997. The koruna came under severe pressure in May 1997 (BIS Papers No 35), and the IMF reports further pressure and temporary interest rate increases in the last quarter of 1997. The overlap in timing makes this a candidate explanation only. Transaction counts alone cannot establish a causal link, and year-end routines or new accounts could also explain the rise.")
H("7. Decomposition")
for k, r in dec.items():
    S(k.title()+" decomposition")
    fig(lambda: decomp(r), f"{k.title()} decomposition of monthly counts", 7)
S("STL decomposition on the log series")
fig(lambda: decomp(stl), "STL decomposition of log monthly counts", 7)
H("8. Model comparison and residual diagnostics")
table(pd.DataFrame({"RMSE": err}).rename_axis("model").round(1))
T(f"The {best} model reconstructs the series with the lower error. An additive model assumes seasonal swings of constant size, while a multiplicative model assumes they grow with the level. In a fast-growing series the second assumption is often more natural. The logarithm turns a multiplicative structure into an additive one, which is why STL was applied to the log series.")
res = dec[best].resid.dropna()
fig(lambda: (plt.subplot(1, 2, 1), plt.hist(res, bins=20), plt.subplot(1, 2, 2), plot_acf(
    res, ax=plt.gca(), lags=20)), f"Residual distribution and autocorrelation ({best})")
T(f"The lag-1 residual autocorrelation is {res.autocorr(1):.2f}. Spikes outside the shaded band indicate structure that the decomposition has not captured. In that case a model with autoregressive terms, or with a second seasonal period, would be worth trying.")
S("Irregular component")
T(f"Using a robust z-score above 3.5 on the STL residual, {len(odd)} month(s) are irregular: {', '.join(x.strftime('%b %Y') for x in odd.index) or 'none'}. Early months, when the bank had few accounts in the data, give large relative changes and should be interpreted with care.")
H("9. Stationarity and autocorrelation")
T(f"The augmented Dickey-Fuller test gives p = {p0:.3f} for the monthly series and p = {p1:.4f} after taking the logarithm and first difference. A p-value below 0.05 rejects the unit-root hypothesis. The raw series {'can' if p0 < .05 else 'cannot'} be treated as stationary by this test, and the transformed series {'can' if p1 < .05 else 'cannot'}.")
fig(lambda: plot_acf(d["count"], ax=plt.gca(), lags=62), "ACF of daily counts")
fig(lambda: plot_pacf(d["count"], ax=plt.gca(),
    lags=62), "PACF of daily counts")
T("Peaks at regular lags point to calendar effects, which motivates lag and calendar features.")
H("10. Feature engineering and forecasting")
T("The features are counts lagged by 1, 2, 7, 14 and 28 days, rolling means over 7 and 30 days shifted by one day to avoid leakage, weekday, day of month, month, a time index and flags for month start and month end. Models were trained on data before 1998 and tested on 1998 as one-day-ahead forecasts. Five-fold time series cross-validation was run inside the training period. A seasonal naive forecast, equal to the value seven days earlier, is the baseline.")
S("Models")
T("Ridge regression is a linear model with a penalty on large coefficients. A random forest averages many decision trees built on random samples. Gradient boosting adds shallow trees one after another, each correcting earlier errors.")
table(R.rename_axis("model"))
fig(lambda: (plt.plot(P.Actual, label="Actual", lw=1), plt.plot(P[R.drop("Seasonal naive").MAE.idxmin(
)], label="Best model", lw=1), plt.legend()), "Actual and predicted counts, 1998")
T(f"{R.MAE.idxmin()} has the lowest mean absolute error, {R.MAE.min():,.0f} transactions. MAPE is sensitive to days with very small counts, so MAE and RMSE are given more weight.")
H("11. Anomaly detection on the real data")
T("Isolation Forest isolates unusual points with fewer random splits than normal points. Daily count, value and mean amount were compared with the typical level for the same kind of day, and 2 percent of days from 1994 onwards were flagged. The year 1993 was excluded because the data is still starting up, with very few transactions. That share is a chosen setting, not an estimate of how often fraud occurs.")
fig(lambda: (plt.plot(d.value, lw=.5), plt.scatter(
    d.index[d.anomaly], d.value[d.anomaly], c="red", s=18)), "Flagged anomaly days")
table(d[d.anomaly].nlargest(15, "value")[["count", "value"]].round(
    0).rename(index=lambda x: x.date()).rename_axis("date"))
H("12. Fraud detection with simulated labels")
T("The source has no fraud labels. To evaluate detectors, 900 fraud events were injected into a copy of the debit transactions, while the original data was left unchanged. A spike is one unusually large debit. A burst is three to six debits on one account in one day. A drain is two or three debits that each take a large share of the balance.",
  "Features were the log amount, the ratio to the account's earlier average, the number of debits that day, the share of balance withdrawn, days since the previous debit and the balance. The same-day count assumes scoring at the end of the day. Training used data before 1998 and testing used 1998.")
table(F.rename_axis("model"))
fig(lambda: F.plot.bar(ax=plt.gca(), rot=10), "Detector comparison")
T("Precision is the share of alerts that are fraud. Recall is the share of fraud that is caught. Accuracy is not reported because fraud is rare. High supervised scores are expected when the features were designed with knowledge of the injected patterns, so they overstate what would be achieved on real fraud.")
H("13. Forecasting, validation and robustness")


def C(k): return pd.read_csv(
    f"data/{k}.csv", index_col=0, parse_dates=k.startswith("forecast"))


S("Classical forecasting models")
T("Monthly counts up to 1997 were used to forecast the twelve months of 1998. SARIMA (1,1,1)(0,1,1,12) and damped exponential smoothing were fitted on the log scale. SARIMA uses data from 1994, because including the sparse start-up year 1993 gave a test MAPE of about 37 percent; this choice was made after seeing that result. The models were compared with a three-month moving average and a seasonal naive forecast. These monthly errors cannot be compared with the daily errors in Section 10.")
MR = C("monthly_results")
table(MR)
T(f"{MR.MAE.idxmin()} has the lowest monthly error.")
S("Forecast beyond the data")
fd = C("forecast_daily")
fm = C("forecast_monthly")
fig(lambda: (plt.plot(d["count"]["1998":], label="Actual"), plt.plot(
    fd, label="Forecast"), plt.legend()), "Daily forecast for the next 90 days")
fig(lambda: (plt.plot(m, label="Actual"), [plt.plot(
    fm[c], label=c) for c in fm], plt.legend()), "Monthly forecast for 1999")
T("The daily forecast feeds each prediction back as input, so errors accumulate with distance. A random forest cannot extrapolate a trend beyond the values it has seen. No 1999 actuals exist in the data, so these forecasts are unverified.")
S("Feature importance")
table(C("importance_forecast"))
table(C("importance_fraud"))
S("Fraud model validation and tuning")
T("Five-fold time series cross-validation was run on the training years. The leaf size and alert threshold were chosen on 1997 using models fitted to earlier years, then applied once to 1998. The tuned forest uses 60 trees, so it differs slightly from the 150-tree forest in Section 12.")
table(C("fraud_tuning"))
S("Unseen fraud patterns")
T("Each pattern was removed from training in turn, and the share of its test cases still caught was measured. Low values show that a supervised model may miss kinds of fraud it has not seen.")
table(C("unseen_pattern"))
H("14. Findings, limitations and recommendations")
S("Findings")
for x in [f"Transaction volume grew strongly over the period.", f"The {best} decomposition fitted better than the alternative.", f"{R.MAE.idxmin()} gave the most accurate one-day forecasts.", f"{F.F1.idxmax()} had the best F1 score on simulated fraud."]:
    doc.add_paragraph(x, style="List Bullet")
S("Limitations")
T("The data is from the 1990s and from one bank. It has no clock times and no genuine fraud labels. The simulated patterns are simpler than real fraud. Six years cannot establish long cycles. Longer-range forecasts could not be checked against actual values.")
S("Recommendations")
T("Plan processing capacity and support around the recurring peak dates. Retrain forecasts as new accounts arrive. Use anomaly flags to prioritise human review, never to block customers automatically. Before any real use, validate the detectors on confirmed fraud cases from the bank.")
H("15. Challenge questions")
for q, a in [("Can trend rise while seasonal variation falls?", "Yes. The two are separate components. A growing bank could smooth its peaks, so the level rises while the swings shrink. A multiplicative model would then show seasonal factors moving towards one in later years."),
             ("Why can additive decomposition mislead when swings grow with level?",
              "It applies one average swing to all years, which overstates early seasonality and understates late seasonality, pushing the difference into the residual."),
             ("Can an economic disruption be mistaken for irregular noise?",
              "Yes. A short shock appears in the residual even though it has an identifiable cause. External evidence is needed to tell it apart from noise. This study did not collect such evidence."),
             ("How is a cycle distinguished from a trend?",
              "A cycle reverses direction, while a trend persists. Several complete rises and falls are needed, which six years may not provide."),
             ("What does autocorrelated residual mean?", "The decomposition has left predictable structure behind, so an autoregressive or multiple-season model may be better.")]:
    S(q)
    T(a)
g = m.groupby(m.index.year)
cv = (g.std()/g.mean()).round(3)
S("Demonstration for question 1")
k = np.arange(72)
demo = pd.Series(100+2*k + (60-0.7*k)*np.sin(2*np.pi*k/12),
                 index=pd.date_range("2000-01-01", periods=72, freq="MS"))
fig(lambda: plt.plot(demo),
    "Constructed series: rising trend with shrinking seasonal swings", 3.5)
T(f"The series above is artificial and was built to isolate the effect: its level rises steadily while its seasonal amplitude falls. In the bank data, the coefficient of variation (standard deviation divided by mean, by year) fell from {cv.loc[1993]:.2f} in 1993 to {cv.loc[1994]:.2f} in 1994 while volume rose. This also includes trend movement within each year and the start-up effect, so it is weak evidence. From 1994 onwards the ratio stayed roughly stable and the absolute variation grew.")
H("16. Conclusion and references")
T("Real banking transactions show clear growth and calendar structure, which tree-based models can use for short-term forecasting. Anomaly detection gives a list of days worth reviewing. Fraud results demonstrate the method on simulated cases and should be confirmed on real labels.")
S("References")
for x in ["Berka, P. and Sochorova, M. PKDD'99 Discovery Challenge financial dataset.", "Hyndman, R. and Athanasopoulos, G. Forecasting: Principles and Practice. OTexts.", "Box, G., Jenkins, G. and Reinsel, G. Time Series Analysis: Forecasting and Control. Wiley.", "Shumway, R. and Stoffer, D. Time Series Analysis and Its Applications. Springer.", "Documentation of pandas, statsmodels and scikit-learn.", "Bank for International Settlements, BIS Papers No 35. https://www.bis.org/publ/bppdf/bispap35j.pdf", "International Monetary Fund, Public Information Notice 98/12. https://www.imf.org/external/np/sec/pn/1998/pn9812.htm"]:
    doc.add_paragraph(x, style="List Number")
doc.save("report/Banking_TimeSeries_Report.docx")
