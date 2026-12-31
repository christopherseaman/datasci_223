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

# Demo 3c. Ten names again. The same ten?

Maya saved Friday's list. Rebuild it from the approved synthetic intake and identify exactly which calls would change. Run every cell from a fresh kernel.

```python
%pip install -q --no-warn-conflicts pandas==3.0.5 pyyaml==6.0.3 pytest==9.2.0
```

## Read the same intake as text

```python
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd
import yaml

base = "https://raw.githubusercontent.com/christopherseaman/datasci_223/631da2ac2d5a1ee8faa68983866bdb35a9f67620/01/demo"
settings = Path("02_config.yaml")
if not settings.exists():
    urlretrieve(f"{base}/{settings}", settings)

config = yaml.safe_load(settings.read_text())
source = Path(config["data"]["input_file"])
cutoff = config["age_cutoff"]
if not source.exists():
    source.parent.mkdir(exist_ok=True, parents=True)
    urlretrieve(f"{base}/{source}", source)

patients = pd.read_csv(source, dtype={"age": "string"})
print(source.name, patients.shape, "Unique headers?", patients.columns.is_unique)
display(patients.loc[patients["patient_id"].isin(["P004", "P009", "P038"]), ["patient_id", "age"]])
```

## Repair the type before filtering

Use a numeric copy so the raw text stays available for debugging. What should happen to someone exactly at the cutoff?

```python
def older_than(intake, cutoff):
    ages = pd.to_numeric(intake["age"], errors="raise")
    if ages.isna().any():
        raise ValueError("Missing age in the intake")
    return intake.assign(age=ages).loc[ages > cutoff]

older = older_than(patients, cutoff)
print("Before:", patients["age"].dtype, "After:", older["age"].dtype)
display(older[["patient_id", "age"]])
```

## Lock in the fix

Three ages are enough to test the boundary. A fourth example tests the conversion.

```python
import pytest

edge_cases = pd.DataFrame({"age": ["64", "65", "66"]})
assert older_than(edge_cases, 65)["age"].tolist() == [66]
with pytest.raises(ValueError):
    older_than(pd.DataFrame({"age": ["not recorded"]}), 65)
print("Boundary and malformed input checks passed.")
```

## Can we trust the saved list?

Read back the export and load Friday's independent file. A set would silently discard duplicates, so inspect both lists first.

```python
friday_file = Path("03_friday.csv")
if not friday_file.exists():
    urlretrieve(f"{base}/{friday_file}", friday_file)
friday = pd.read_csv(friday_file)

older[["patient_id", "age"]].to_csv("age_follow_up.csv", index=False)
today = pd.read_csv("age_follow_up.csv")
for label, table in [("Friday", friday), ("Today", today)]:
    ids = table["patient_id"]
    assert ids.notna().all() and ids.str.strip().ne("").all(), f"{label}: blank ID"
    assert ids.is_unique, f"{label}: duplicate ID"
    print(label, len(ids), "unique IDs")

assert set(today["patient_id"]) == set(older["patient_id"])
```

## Who would get a different call?

Subtract Friday from today to find additions. Reverse the subtraction for removals. Check each change against the original age.

```python
before = set(friday["patient_id"])
after = set(today["patient_id"])
changes = []
for patient_id in sorted(after - before):
    changes.append({"patient_id": patient_id, "action": "add"})
for patient_id in sorted(before - after):
    changes.append({"patient_id": patient_id, "action": "remove"})

corrections = pd.DataFrame(changes, columns=["patient_id", "action"])
corrections.to_csv("age_corrections.csv", index=False)
display(corrections.merge(patients[["patient_id", "age"]], on="patient_id", how="left"))
```

**Checkpoint.** Both lists contain ten unique IDs. P009 is 66 and belongs on the list. P038 is exactly 65 and drops off. P004 remains on both. Restart and Run All to reproduce both CSVs.
