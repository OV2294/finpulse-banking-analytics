# Transaction Pulse

**Banking Transaction Pattern and Fraud Anomaly Analysis**
MSc Data Science, Semester II · Time-Series & Forecasting Analytics (26PMDS203) · KES Shroff College, Mumbai

The project studies six years of anonymised bank transactions, forecasts daily and monthly activity, flags unusual days and compares fraud detection models.

> **Important:** the transactions are real, but the dataset has no fraud labels. All fraud cases are **simulated**. This is a student project, not a banking service.

## Dataset

PKDD'99 Discovery Challenge financial dataset (Berka), prepared by Petr Berka and Marta Sochorova: a Czech bank, 1993–1998, amounts in CZK. The transaction table (`data/trans.asc`, about 1.06 million rows) was obtained from the `ldaniel/R_Bank_Berka` repository on GitHub.

## Features

- Cleaning and preprocessing on a daily calendar
- Additive, multiplicative and STL decomposition, ADF test, ACF and PACF
- Lag, rolling-window and calendar features
- Forecasting with Ridge, Random Forest, Gradient Boosting, SARIMA, exponential smoothing, moving average and seasonal naive
- Anomaly detection with Isolation Forest (1993 excluded as a start-up period)
- Simulated fraud detection with cross-validation, threshold tuning and an unseen-pattern test
- Streamlit dashboard, Power BI guide, 3D website, notebook and Word report

## Project structure

| Path | Purpose |
|---|---|
| `pipeline.py` | Cleaning, features, forecasting models, anomalies |
| `fraud.py` | Fraud simulation and detectors |
| `extras.py` | Monthly models, future forecasts, fraud validation |
| `report.py` | Builds the Word report |
| `app.py` | Streamlit dashboard |
| `analysis.ipynb` | Notebook of the analysis |
| `data/` | Source data and generated results |
| `powerbi/` | Theme and build guide |
| `report/` | Project report |
| `website/index.html` | Project website |
| `.streamlit/config.toml` | Dashboard theme |

## Setup

You need Python 3.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

## Run

Run these from the project folder, in this order:

```bash
python pipeline.py
python fraud.py
python extras.py
python report.py        # overwrites the report, including manual edits
streamlit run app.py    # opens http://localhost:8501
```

## Dashboard

Tabs: **Overview, Anomalies, Decomposition, Models, Fraud, Forecast**.

To load another dataset, upload a CSV, TXT or ASC file in the sidebar and choose the date and amount columns. It needs at least 60 days of data. The Fraud and Forecast tabs cover the built-in dataset only.

The Models tab trains on the first 80% of the selected days and tests on the last 20%, so its numbers differ from the tables below.

## Results

### Daily forecasting (one day ahead, tested on 1998)

| Model | MAE | RMSE | MAPE % |
|---|---|---|---|
| Random forest | 110.41 | 313.83 | 10.17 |
| Gradient boosting | 121.34 | 359.81 | 10.27 |
| Ridge regression | 590.07 | 1171.42 | 137.28 |
| Seasonal naive | 976.28 | 2212.71 | 130.54 |

### Monthly forecasting (12 months of 1998)

| Model | MAE | RMSE | MAPE % |
|---|---|---|---|
| Exponential smoothing | 1199.06 | 1843.28 | 4.86 |
| Moving average (3 months) | 2027.17 | 5136.05 | 5.65 |
| Seasonal naive | 3941.25 | 4494.77 | 14.27 |
| SARIMA | 3640.70 | 4775.86 | 14.47 |

### Fraud detection (simulated, tested on 1998)

| Model | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Random forest | 0.855 | 0.874 | 0.864 | 0.923 |
| Gradient boosting | 0.812 | 0.861 | 0.835 | 0.906 |
| Logistic regression | 0.888 | 0.781 | 0.831 | 0.882 |
| Isolation forest | 0.206 | 0.292 | 0.242 | 0.247 |

When a fraud pattern was left out of training, the tuned random forest caught 4.6% of spikes, 33.1% of bursts and 56.1% of drains.

## Website

Open `website/index.html` in a browser. It needs an internet connection for Three.js and fonts, and its figures are embedded in the file, so they don't update when the scripts are rerun.

## Power BI

Follow `powerbi/GUIDE.md` to build the report in Power BI Desktop. No `.pbix` file is included.

## Limitations

- The data is old, from one bank, and has no clock times.
- Fraud scores describe simulated patterns, not real-world performance.
- Flagged days are statistical anomalies, not confirmed fraud.
- The 1999 forecasts cannot be checked against actual values.
- SARIMA was not tuned, and its training starts in 1994, a choice made after seeing the test result.

## References

- Berka, P. and Sochorova, M. PKDD'99 Discovery Challenge financial dataset.
- Hyndman, R. and Athanasopoulos, G. *Forecasting: Principles and Practice*.
- Box, G., Jenkins, G. and Reinsel, G. *Time Series Analysis: Forecasting and Control*.

## Author

Omkar Vaidya · MSc Data Science, Roll No. 40
[LinkedIn](https://www.linkedin.com/in/omkar-vaidya-31591534b/)
