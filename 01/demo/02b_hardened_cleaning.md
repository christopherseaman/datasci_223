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

# Demo 2b. Decide which batches to release

Maya wants the source team to know which check held each batch. Run all cells. Write down the first failed field and how many rows the report holds. Use the log to distinguish the number of invalid values from the size of the held batch.

---

## Standalone setup

```python
%pip install -q pandas pyyaml matplotlib
from pathlib import Path
from urllib.request import urlretrieve

DEMO_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
DATA_DIR = DEMO_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
base = "https://raw.githubusercontent.com/christopherseaman/datasci_223/main/01/demo/data"
for name in ("patient_intake.csv", "patient_intake_missing_height.csv", "patient_intake_bad_values.csv"):
    if not (DATA_DIR / name).exists():
        urlretrieve(f"{base}/{name}", DATA_DIR / name)
if not (DEMO_DIR / "02_config.yaml").exists():
    urlretrieve("https://raw.githubusercontent.com/christopherseaman/datasci_223/main/01/demo/02_config.yaml", DEMO_DIR / "02_config.yaml")
```

## Setup: Load config and initialize logging

```python
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

# Load configuration from YAML instead of hardcoding
DEMO_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
CONFIG_PATH = DEMO_DIR / "02_config.yaml"

with open(CONFIG_PATH) as f:
    CONFIG = yaml.safe_load(f)

# Set up logging with config-driven level
logging.basicConfig(
    level=getattr(logging, CONFIG["logging"]["level"]),
    format=CONFIG["logging"]["format"]
)

logging.info("Configuration loaded from %s", CONFIG_PATH.name)
```

---

## Helper functions: validate schema and bounds

```python
def load_patient_data(csv_path: Path, required_cols: list[str]) -> pd.DataFrame:
    """
    Load CSV and validate required columns exist.

    Raises:
        FileNotFoundError: If CSV doesn't exist
        ValueError: If required columns missing
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Data file not found: {csv_path}\n"
            f"Check the path in {CONFIG_PATH.name}"
        )

    df = pd.read_csv(csv_path)
    logging.info("Loaded %d rows from %s", len(df), csv_path.name)

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns: {missing_cols}\n"
            f"Available columns: {list(df.columns)}"
        )

    return df[required_cols].copy()


def validate_bounds(df: pd.DataFrame, bounds: dict) -> pd.DataFrame:
    """
    Validate numeric columns are within realistic bounds.

    Raises:
        ValueError: If numeric values are missing, invalid, or outside the allowed range
    """
    df = df.copy()

    # Convert to numeric and check for non-numeric values
    numeric_cols = list(bounds.keys())
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    invalid_rows = df[numeric_cols].isna().any(axis=1).sum()
    if invalid_rows:
        raise ValueError(f"Missing or non-numeric values in {invalid_rows} rows across {numeric_cols}")

    for col, limits in bounds.items():
        out_of_bounds = ~df[col].between(limits["min"], limits["max"])
        if out_of_bounds.any():
            raise ValueError(
                f"Column '{col}' has {out_of_bounds.sum()} values outside "
                f"[{limits['min']}, {limits['max']}]"
            )

    logging.info("Bounds validation passed for %s", numeric_cols)
    return df


def calculate_bmi(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pure function: calculate BMI and category.

    Doesn't modify input df, returns new df with added columns.
    """
    df = df.copy()
    df["height_m"] = df["height_cm"] / 100
    df["bmi"] = (df["weight_kg"] / (df["height_m"] ** 2)).round(1)

    # Use config thresholds for categorization
    thresholds = CONFIG["bmi_thresholds"]
    df["bmi_category"] = pd.cut(
        df["bmi"],
        bins=[0, thresholds["underweight"], thresholds["normal"],
              thresholds["overweight"], float("inf")],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
        right=False
    )

    return df
```

---

## Happy path: clean data processing

```python
# Load file path from config
data_path = DEMO_DIR / CONFIG["data"]["input_file"]
logging.info("Processing: %s", data_path.name)

# Validate schema and bounds before any calculations
intake_df = load_patient_data(data_path, CONFIG["required_columns"])
validated_df = validate_bounds(intake_df, CONFIG["bounds"])

# Calculate BMI using pure function
logging.info("Calculating BMI for %d patients", len(validated_df))
results_df = calculate_bmi(validated_df)

# Report the configured cutoff separately from category labels.
cutoff = CONFIG["bmi_thresholds"]["overweight"]
above_cutoff = results_df["bmi"] > cutoff
logging.info("Found %d patients strictly above BMI %g", above_cutoff.sum(), cutoff)

# Display results
results_df[["patient_id", "age", "sex", "bmi", "bmi_category"]].head(10)
```

---

## Compare accepted and rejected batches

The schema failure stops the missing-height file before calculation. The bounds failure stops the impossible values. Each exception describes the violated contract without listing individual records.

```python
outcomes = [{"fixture": "Clean intake", "Accepted": len(results_df), "Rejected": 0}]
for name, label, expected in [
    ("patient_intake_missing_height.csv", "Missing height column", "Missing required columns"),
    ("patient_intake_bad_values.csv", "Invalid measurements", "outside"),
]:
    path = DATA_DIR / name
    rows_in_batch = len(pd.read_csv(path))
    try:
        loaded = load_patient_data(path, CONFIG["required_columns"])
        validate_bounds(loaded, CONFIG["bounds"])
    except ValueError as error:
        if expected not in str(error):
            raise
        logging.info("Rejected %d rows as one batch: %s", rows_in_batch, error)
        outcomes.append({"fixture": label, "Accepted": 0, "Rejected": rows_in_batch})
    else:
        raise AssertionError(f"{label} passed its contract.")

counts = pd.DataFrame(outcomes).set_index("fixture")
display(counts)
ax = counts.plot.barh(stacked=True, color=["#206c57", "#af4933"])
ax.set_xlabel("Rows per batch")
ax.set_ylabel("")
ax.set_title("Intake decision by fixture")
plt.tight_layout()
plt.show()
```

Checkpoint. The accepted batch has 50 rows, including 14 with BMI strictly above the configured cutoff of 30. Each malformed batch holds 10 rows. Carry the accepted 50 rows into the follow-up report. Some rows in a held batch may be usable after the source is corrected.

## Change a reporting cutoff

In `02_config.yaml`, set `bmi_thresholds.overweight` to `29.2` and rerun all cells. If Colab is running the notebook, open `02_config.yaml` in its Files panel. Check the cutoff in the log and P001's rounded BMI in the clean output. How many rows are strictly above the new cutoff? Set the value back to `30` and rerun to confirm the original count.
