# Demo 3c. Verify and save the repaired list

Maya needs the IDs that survive the filter. This notebook uses the same fixture and rule as the failing report. Run all cells from a fresh kernel in VS Code or Colab.

## Load the same synthetic intake

```python
%pip install -q pandas
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

source = Path("data/patient_intake.csv")
if not source.exists():
    source.parent.mkdir(exist_ok=True)
    urlretrieve(
        "https://raw.githubusercontent.com/christopherseaman/datasci_223/main/01/demo/data/patient_intake.csv",
        source,
    )
patients = pd.read_csv(source, dtype={"age": "string"})
print(f"Loaded {len(patients)} rows. Age dtype: {patients['age'].dtype}")
```

## Convert before applying the threshold

```python
def older_than(intake, cutoff):
    ages = pd.to_numeric(intake["age"], errors="raise")
    return intake.assign(age=ages).loc[ages > cutoff]

older = older_than(patients, 65)
print(f"Rows older than 65: {len(older)} of {len(patients)}")
```

## Keep a boundary check

The rule excludes an age exactly equal to 65. A malformed value raises an error at conversion, where its source can be diagnosed.

```python
edge_cases = pd.DataFrame({"age": ["64", "65", "66"]})
assert older_than(edge_cases, 65).index.tolist() == [2]

malformed = pd.DataFrame({"age": ["not recorded"]})
try:
    older_than(malformed, 65)
except ValueError as error:
    print(f"Malformed age rejected: {type(error).__name__}")
else:
    raise AssertionError("Malformed age passed conversion.")
```

## Save the rows Maya can inspect

Compare the saved IDs with the selected IDs. A duplicate can replace a missing patient while leaving the row count unchanged.

```python
queue = older[["patient_id", "age"]]
queue.to_csv("age_follow_up.csv", index=False)
saved = pd.read_csv("age_follow_up.csv")
assert saved["patient_id"].is_unique
assert set(saved["patient_id"]) == set(older["patient_id"])
display(saved)
```

Checkpoint. `age_follow_up.csv` contains 10 rows from the 50-row intake, including P004. P038 is exactly 65 and stays out. Restart and Run All, then check the same rows again.
