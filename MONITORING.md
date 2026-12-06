# Drift Monitoring

The drift job compares the processed training split (reference) with simulated production data based on the test split using Evidently's `DataDriftPreset`. Unless `--current` is supplied, the script shifts `Age` by 15 years and scales `MonthlyIncome` by 1.5 to demonstrate detectable drift. It prints the drifted features and overall share, writes `reports/drift_report.html`, and exits with status 1 when the configured maximum share is exceeded.

Run the check after preprocessing:

```powershell
python src/monitor_drift.py
```

## 1. Which features showed drift and why?

The default simulation shifts `Age` and scales `MonthlyIncome`, so those are intentional drift signals. On the full 1,470-row dataset and current 60/20/20 split, Evidently also flagged `JobLevel`, `JobRole`, and `RelationshipSatisfaction`; the overall drift share was 0.167 (5 of 30 features), below the configured 0.50 gate. These additional flags can reflect natural differences between the training and simulated current samples. Results can vary with the split and statistical test. The attrition label is excluded because this check targets input-data drift.

## 2. Would this drift likely affect model performance?

Potentially. Shifts in age, income, and job attributes can change predictions. This simulated comparison is a monitoring demonstration, not evidence that real-world model performance has degraded; labeled production outcomes and evaluation metrics are required to measure impact.

## 3. What action is recommended?

Investigate first: inspect the HTML report, validate the source distributions, and check for collection or schema changes. Continue monitoring while gathering labeled outcomes; retrain only if recent evaluation shows the configured performance gate is no longer met. Record the investigation and decision with the report.