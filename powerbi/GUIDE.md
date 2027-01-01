# Power BI dashboard
1. Get data > Text/CSV: data/daily.csv, data/daily_by_operation.csv, data/fraud_results.csv, data/fraud_flags.csv
2. View > Themes > Browse > powerbi/theme.json
3. Modeling > New measure (one at a time):
   Total Transactions = SUM(daily[count])
   Total Value = SUM(daily[value])
   Anomaly Days = CALCULATE(COUNTROWS(daily), daily[anomaly] = TRUE())
4. Page 1 Overview: 3 cards, line chart (date, value), column chart (operation, sum of size), date slicer
5. Page 2 Anomalies: line chart (date, count), table of date/count/value filtered to anomaly = True
6. Page 3 Fraud (SIMULATED): clustered columns (model; Precision, Recall, F1), table of fraud_flags
