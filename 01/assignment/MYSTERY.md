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

# The Case of the Forty Patients

Maya put the calls on hold. The draft has the expected number of names, but the lab says someone is missing. Did the clinic use the wrong batch? Did the scoring code drop someone? Or does the printed list disagree with the data?

Start with a fresh kernel. Complete the `TODO` cells and repair three defects in the scoring code. Keep [the file rules](CHECKS.md) handy.

## 1. Check the delivery

Read [config.yaml](config.yaml). The input file is the lab's proposed source. Two other files arrived with it. Inspect the batches before trusting the filenames.

```python
import logging
from pathlib import Path

import pandas as pd
import yaml

config = yaml.safe_load(Path("config.yaml").read_text())
source = Path(config["data"]["input_file"])
paths = [source] + [Path(name) for name in config["data"]["other_batches"]]
log = logging.getLogger("lab")
log.setLevel(logging.INFO)
log.propagate = False
if not log.handlers:
    log.addHandler(logging.StreamHandler())

batches = {}
for path in paths:
    batches[path] = pd.read_csv(path)
    log.info("Loaded %d rows from %s", len(batches[path]), path.name)

display(pd.DataFrame(config["bounds"]).T)
display(batches[source].head(3))
```

### Would you release the whole file?

Complete the two checks in order. Hold the whole batch at the first failure. Record only the number of bad values in the failing field. A missing column makes that number unknowable. Both limits are inclusive.

```python
def audit_batch(frame, path, required, bounds):
    hold = dict(source=path.name, decision="hold", held_rows=len(frame))
    # TODO: Return the missing_column decision if a required field is absent.
    # TODO: Return the out_of_bounds decision if a field fails its range check.
    return dict(hold, decision="release", field="", reason="ok", invalid_rows=0, held_rows=0)


decisions = []
for path, frame in batches.items():
    decision = audit_batch(frame, path, config["required_columns"], config["bounds"])
    log.info("%s: %s (%s)", path.name, decision["decision"], decision["reason"])
    decisions.append(decision)

audit = pd.DataFrame(decisions)
display(audit)
assert (audit["decision"] == "release").sum() == 1, "Check both malformed batches."
if decisions[0]["decision"] != "release":
    raise ValueError(f"{source.name} is on hold. Check the field and limits.")
audit.to_csv("batch_audit.csv", index=False)
patients = batches[source].copy()
```

### Check the lab's receipt

The lab recorded 50 rows and 14 rounded BMIs above 30. Maya wants the count at the second configured cutoff too. Calculate BMI from kilograms and **metres**, rounding to one decimal before comparing. Log each count without names or IDs. These counts help verify the file. They play no part in deciding who gets a call.

```python
# TODO: Calculate rounded BMI for patients. Count strictly above each report_cutoffs value.
# Save cutoff_summary.csv with cutoff and count_above. Display the two counts.
```

## 2. Reconstruct the queue

The lab sent this rule with the broken notebook. Check the values at both boundaries before trusting the preview.

| Fasting glucose in mg/dL | Band | Call? |
| --- | --- | --- |
| Below 100 | `routine` | No |
| 100 up to 126, excluding 126 | `review` | Yes |
| 126 or more | `priority_review` | Yes |

The next cells have three bugs. Two stop execution. One produces a plausible result. Use **Debug Cell** to inspect the failing value and its type. After each repair, rerun from the cell that created the value.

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

```python
# TODO: Add assertions for review_band at 99, 100 and 126.
selected = patients.loc[patients["review_band"].eq("review")].copy()
print("Selected for follow-up:", len(selected))
```

### Are all the selected patients scored once?

Maya sees the three highest scores first. A score is glucose minus 100, plus half the patient's age, rounded to one decimal. Check which record the loop visits first and which it tries to read last.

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
print("Scored for follow-up:", len(queue))
display(queue.sort_values("priority_score", ascending=False).head(3))
```

```python
# TODO: Save the full queue to review_queue.csv with one row per eligible patient.
```

## 3. Stop the wrong call

Read the queue back from disk. Check for blank and repeated IDs **before** comparing sets. Both lists should have forty unique IDs.

```python
draft = pd.read_csv("draft_queue.csv")
saved = pd.read_csv("review_queue.csv")
# TODO: Check the IDs in each file. Which IDs appear on only one list?
```

Write `corrections.csv` with one `patient_id` and `action` per change. Use `add` to put someone on the draft and `remove` to take someone off. Display the changes alongside the original glucose values so Maya can see why the calls change. Keep the measurements out of the corrections file.

```python
# TODO: Save the changes and display the evidence from the released intake.
```

<details>
<summary>Stuck? Open the case notes.</summary>

- **Batches.** Try `dict(hold, field=field, reason="missing_column", invalid_rows=None)`. For a present column, inspect `~values.between(low, high)`.
- **Comparison.** What does `repr` show for the first glucose value? How does that compare with the type of `100`?
- **Selection.** Compare the band counts before and after filtering. Which bands get a call?
- **Scoring.** A list with four items ends at position three. Can you visit each record directly?
- **Draft.** Subtract the draft IDs from the saved IDs. What would reversing the subtraction tell you?

</details>

## Close the case

Restart and Run All. The notebook should recreate four CSVs. The fifth file comes from the [setup command](README.md). Check the saved results below before pushing.

```python
from check_assignment import run_checks

result = run_checks()
```
