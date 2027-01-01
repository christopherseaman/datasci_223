---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Lab review queue

Maya needs a list of calls for the clinic and a short list of changes to the draft. Use the batch released by [intake.py](intake.py). The lab uses synthetic glucose values for this exercise. BMI has no role in selecting calls.

## Read the audit

Run the script first. Restart the kernel after editing the script. Confirm that only the proposed input passed both checks.

```python
from pathlib import Path

import pandas as pd

from intake import load_config

audit = pd.read_csv("batch_audit.csv")
display(audit)
config = load_config(Path("config.yaml"))
source = Path(config["data"]["input_file"])
released = audit.loc[audit["decision"] == "release", "source"]
if released.tolist() != [source.name]:
    raise ValueError("Check the intake audit before preparing calls.")
patients = pd.read_csv(source)
print("Released rows:", len(patients))
```

## Debug the lab report

Three defects affect the report. Two raise exceptions and one silently drops eligible patients. Use **Debug Cell** to inspect the values before the comparison, after filtering and inside the loop.

| Fasting glucose in mg/dL | Band | Include in queue |
| --- | --- | --- |
| Below 100 | `routine` | No |
| 100 up to but excluding 126 | `review` | Yes |
| 126 and above | `priority_review` | Yes |

```python
patients["glucose_mg_dl"] = patients["fasting_glucose_mg_dl"]
patients["glucose_mg_dl"] = patients["glucose_mg_dl"].astype(str)
display(patients[["patient_id", "glucose_mg_dl"]].head())
```

```python
def review_band(glucose):
    if glucose < 100:
        return "routine"
    if glucose < 126:
        return "review"
    return "priority_review"


patients["review_band"] = patients["glucose_mg_dl"].apply(review_band)
display(patients["review_band"].value_counts())
```

### Test the filter before repairing it

Use the three rows below to write a regression test. Add an `assert` that compares the glucose values returned by `select_for_review(edges)` with the expected list. The rows are already in ascending order. Check the actual values, since two rows could still be the wrong two.

Run the test against the original filter and observe the failure. Repair the filter, rerun both cells and keep the passing assertion.

```python
def select_for_review(frame):
    return frame.loc[frame["review_band"].eq("review")].copy()
```

```python
edges = pd.DataFrame({"glucose_mg_dl": [99, 100, 126]})
edges["review_band"] = edges["glucose_mg_dl"].apply(review_band)
display(select_for_review(edges))
# TODO: Assert that the filter keeps exactly the two eligible values.
```

```python
selected = select_for_review(patients)
display(selected["review_band"].value_counts())
```

### Score each selected patient once

The priority score is glucose minus 100, plus half the patient's age, rounded to one decimal. Compare the first and last records visited by the loop with those in `selected`.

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

queue = pd.DataFrame(priority_patients)
print("Patients scored:", len(queue))
display(queue.sort_values("priority_score", ascending=False).head(3))
```

```python
# TODO: Save the full queue to review_queue.csv with one row per eligible patient.
```

## Compare the two call lists

Read the queue back from disk. Check for blank and repeated IDs **before** comparing sets. Both lists should have forty unique IDs.

```python
draft = pd.read_csv("draft_queue.csv")
saved = pd.read_csv("review_queue.csv")
# TODO: Check IDs in each file, then compare membership in both directions.
```

Save `corrections.csv` with one `patient_id` and `action` per change. Use `add` for IDs only in the rebuilt queue and `remove` for IDs only in the draft. Display the changes alongside the original glucose values so Maya can verify each decision. Keep measurements out of the corrections file.

```python
# TODO: Save the changes and display the matching glucose values.
```

<details>
<summary>Debugging hints</summary>

- Compare `repr` of the first glucose value with the type of `100`.
- Use `.tolist()` on a column to compare its values with a Python list.
- A list with four items ends at position three.
- Subtract the draft IDs from the saved IDs for additions. Reverse the subtraction for removals.

</details>

## Check the saved results

Run `uv run python3 intake.py` from the assignment folder. Restart the kernel and **Run All** to recreate the queue and corrections. [CHECKS.md](CHECKS.md) describes the five files checked below.

```python
from check_assignment import run_checks

result = run_checks()
```
