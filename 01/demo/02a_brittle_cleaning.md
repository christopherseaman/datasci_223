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

# Demo 2a. Inspect what the unchecked report accepts

Maya needs to decide which batches can feed the follow-up report. Run all cells. Which file stops at the BMI calculation, and which file yields a result you would send back to the source team?

---

## Standalone setup

```python
%pip install -q pandas
from pathlib import Path
from urllib.request import urlretrieve

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
base = "https://raw.githubusercontent.com/christopherseaman/datasci_223/main/01/demo/data"
for name in ("patient_intake.csv", "patient_intake_missing_height.csv", "patient_intake_bad_values.csv"):
    if not (DATA_DIR / name).exists():
        urlretrieve(f"{base}/{name}", DATA_DIR / name)
```

## Load and inspect data

```python
import pandas as pd

# Hardcoded path - breaks if file moves or doesn't exist
df = pd.read_csv("data/patient_intake.csv")

# No validation - assumes columns exist
df.head()
```

---

## Calculate BMI

```python
# No type checking - fails if values are strings
# No bounds checking - allows impossible values
df["height_m"] = df["height_cm"] / 100
df["bmi"] = df["weight_kg"] / (df["height_m"] ** 2)
df["bmi"] = df["bmi"].round(1)

df[["patient_id", "weight_kg", "height_cm", "bmi"]].head()
```

---

## Categorize BMI

```python
# No handling for missing values
df["bmi_category"] = pd.cut(
    df["bmi"],
    bins=[0, 18.5, 25, 30, float("inf")],
    labels=["Underweight", "Normal", "Overweight", "Obese"],
    right=False
)

df[["patient_id", "bmi", "bmi_category"]].head(10)
```

---

## Filter and summarize

```python
# Silent failure if filtering removes all rows
high_bmi = df[df["bmi"] > 30]
print(f"Patients with BMI > 30: {len(high_bmi)}")

# No logging - can't trace what happened during analysis
summary = df.groupby("bmi_category", observed=False)["patient_id"].count()
print("\nBMI category distribution:")
print(summary)
```

---

## Observe two failures with the supplied files

The missing-height batch raises a `KeyError` at the point where the calculation tries to use the field. The impossible measurements instead produce a numeric result that looks like a successful calculation.

```python
missing_height = pd.read_csv(DATA_DIR / "patient_intake_missing_height.csv")
try:
    _ = missing_height["weight_kg"] / (missing_height["height_cm"] / 100) ** 2
except KeyError as error:
    if error.args != ("height_cm",):
        raise
    print("Expected failure: KeyError for height_cm")
else:
    raise AssertionError("The missing-height fixture now contains height_cm.")

bad_values = pd.read_csv(DATA_DIR / "patient_intake_bad_values.csv")
bad_values["bmi"] = bad_values["weight_kg"] / (bad_values["height_cm"] / 100) ** 2
display(bad_values[["weight_kg", "height_cm", "bmi"]].head(5).round(1))
```

Checkpoint. The clean batch calculates BMI for 50 rows, and 14 are strictly above 30. A 500 kg entry in the bad-value batch produces a BMI of 159.6. In the checked report, watch where each bad batch stops before calculation.
