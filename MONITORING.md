# Drift Monitoring

The drift job compares the processed training split (reference) with simulated production data based on the test split using Evidently's `DataDriftPreset`. Unless `--current` is supplied, the script shifts `Age` by 15 years and scales `MonthlyIncome` by 1.5 to demonstrate detectable drift. It prints the drifted features and overall share, writes `reports/drift_report.html`, and exits with status 1 when the configured maximum share is exceeded.

Run the check after preprocessing:

```powershell
python src/monitor_drift.py
```

## 1. Which features showed drift and why?

The default simulation shifts `Age` and `MonthlyIncome`, so those are the expected drift signals. Evidently reports the actual detected feature names; results can differ with the dataset size and statistical test. The attrition label is excluded because this check targets input-data drift. The default gate allows at most 50% of feature columns to be classified as drifted.

## 2. Would this drift likely affect model performance?

Potentially. Age and income influence the model's input space, so a sustained shift can change prediction behavior. The simulated shift does not establish that real-world performance has degraded; labeled production outcomes and evaluation metrics are needed to measure impact.

## 3. What action is recommended?

Investigate first: inspect the HTML report, validate the source distributions, and check for collection or schema changes. Continue monitoring while gathering labeled outcomes; retrain only if recent evaluation shows the configured performance gate is no longer met. Record the investigation and decision with the report.