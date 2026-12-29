---
jupyter:
    jupytext:
        text_representation:
            extension: .md
            format_name: markdown
            format_version: "1.3"
    kernelspec:
        display_name: Python 3
        language: python
        name: python3
---

# Assignment 01. Rebuild Maya's lab follow-up queue

Maya needs one scored row per patient whose synthetic fasting glucose reaches the exercise cutoff. This notebook stops before producing the queue. Fix each failure, check the selected records, then restart the kernel and Run All. The [handout](README.md) defines the expected artifact and cutoff rules.

## Load the supplied intake

```python
import pandas as pd

patients = pd.read_csv("data/patient_intake.csv")
print(f"Loaded {len(patients)} patients")
```

## Inspect the glucose column before the comparison

```python
patients["glucose_mg_dl"] = patients["fasting_glucose_mg_dl"]

# Convert to string for display formatting.
patients["glucose_mg_dl"] = patients["glucose_mg_dl"].astype(str)

print(patients[["patient_id", "glucose_mg_dl"]].head())
```

## Assign the review band

```python
def review_band(glucose):
    if glucose < 100:
        return "routine"
    if glucose < 126:
        return "review"
    return "priority_review"


patients["review_band"] = patients["glucose_mg_dl"].apply(review_band)
print(patients["review_band"].value_counts())
```

## Select the follow-up rows

```python
selected = patients.loc[patients["review_band"].eq("review")].copy()
print(f"Selected for follow-up: {len(selected)}")
```

## Score the selected patients

Pause in the loop. Compare the ID it visits with the first and last IDs in `records`.

```python
priority_patients = []
records = selected.to_dict("records")

for i in range(1, len(records) + 1):
    patient = records[i]
    glucose = float(patient["glucose_mg_dl"])
    age = int(patient["age"])
    score = (glucose - 100) + age * 0.5
    priority_patients.append({
        "patient_id": patient["patient_id"],
        "glucose_mg_dl": glucose,
        "age": age,
        "review_band": patient["review_band"],
        "priority_score": round(score, 1),
    })

print(f"Scored for follow-up: {len(priority_patients)}")
preview = sorted(priority_patients, key=lambda row: row["priority_score"], reverse=True)
display(pd.DataFrame(preview[:3]))
```

## Save the evidence Maya will review

Save the complete queue so Maya can check the selected IDs beyond the preview. Follow the handout's CSV column names and compare the rows around the two cutoffs before submission.

```python
# TODO: Save every scored row to review_queue.csv with the five handout columns.
```

## Check the saved assignment artifacts

Complete the evidence in [CHECKS.md](CHECKS.md) before running this cell.

```python
from check_assignment import run_checks

result = run_checks()
```
