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

# Demo 2b. Which batches can Maya release?

Maya needs the filename, the first failed check and the number of rows on hold. Run the cells in order. A single invalid measurement holds the whole batch for correction.

```python
%pip install -q --no-warn-conflicts pandas==3.0.5 pyyaml==6.0.3 matplotlib==3.11.1 pytest==9.2.0
```

## Check the settings before judging the data

```python
import logging
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import yaml

base = "https://raw.githubusercontent.com/christopherseaman/datasci_223/631da2ac2d5a1ee8faa68983866bdb35a9f67620/01/demo"
settings = Path("02_config.yaml")
if not settings.exists():
    urlretrieve(f"{base}/{settings}", settings)
config = yaml.safe_load(settings.read_text())
source = Path(config["data"]["input_file"])
files = [source, source.with_name("patient_intake_missing_height.csv"),
         source.with_name("patient_intake_bad_values.csv")]
for path in files:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urlretrieve(f"{base}/{path}", path)

display(pd.DataFrame(config["bounds"]).T)
```

Reversed limits would flag every record. Test the configuration check with a tiny example before using the real settings.

```python
def check_limits(bounds):
    for field, limits in bounds.items():
        if limits["min"] > limits["max"]:
            raise ValueError(f"Reversed limits for {field}")

with pytest.raises(ValueError, match="Reversed limits for height_cm"):
    check_limits({"height_cm": {"min": 230, "max": 120}})

check_limits(config["bounds"])
print("Limits OK. Reporting cutoffs:", config["report_cutoffs"])
```

## Give each batch a paper trail

A notebook may already have logging configured. Give this report its own logger and attach a handler only once. Keep names and IDs out of the log.

```python
log = logging.getLogger("intake")
log.setLevel(config["logging"]["level"])
log.propagate = False
if not log.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(config["logging"]["format"]))
    log.addHandler(handler)

batches = {}
for path in files:
    batches[path] = pd.read_csv(path)
    log.info("Loaded %d rows from %s", len(batches[path]), path.name)
```

## Where should the calculation stop?

Inspect names before selecting columns. Two distinct names can become identical during cleaning.

```python
def normalize_column_name(name):
    return name.strip().lower().replace(" ", "_")

names = ["patient_id", "Age", "age"]
cleaned = [normalize_column_name(name) for name in names]
display(pd.DataFrame({"original": names, "cleaned": cleaned}))
print(len(names), "columns but", len(set(cleaned)), "distinct names")
```

Keep the first reason for holding each file. A missing column prevents counting individual invalid values, so leave that count blank. The exercise accepts both endpoints of each range.

```python
def audit_batch(df, path, required, bounds):
    row = dict(source=path.name, decision="hold", held_rows=len(df))
    for field in required:
        if field not in df:
            return dict(row, field=field, reason="missing_column", invalid_rows=None)

    for field, limits in bounds.items():
        values = pd.to_numeric(df[field], errors="coerce")
        invalid = values.isna() | ~values.between(limits["min"], limits["max"])
        if invalid.any():
            return dict(row, field=field, reason="out_of_bounds", invalid_rows=int(invalid.sum()))

    return dict(row, decision="release", field="", reason="ok", invalid_rows=0, held_rows=0)

decisions = []
for path, frame in batches.items():
    names = frame.columns.map(normalize_column_name)
    if len(set(names)) != len(names):
        raise ValueError(f"{path.name}: duplicate headers after cleaning")
    frame.columns = names
    decisions.append(audit_batch(frame, path, config["required_columns"], config["bounds"]))

audit = pd.DataFrame(decisions)
audit.to_csv("batch_audit.csv", index=False)
display(audit)
```

### Two bad weights. Why hold ten rows?

The first failed field tells the source team where to begin. The whole file stays out until all checks pass.

```python
counts = audit.set_index("source")[["held_rows"]].copy()
counts["released_rows"] = [len(frame) for frame in batches.values()] - counts["held_rows"]
counts.index = ["Clean intake", "Missing height", "Invalid measurements"]
ax = counts[["released_rows", "held_rows"]].plot.barh(
    stacked=True, color=["#206c57", "#af4933"], figsize=(7, 3)
)
ax.set(xlabel="Rows", ylabel="", title="Which rows can feed the report?")
ax.legend(["Released", "Held"])
plt.tight_layout()
plt.show()
```

## Require a release before computing BMI

```python
def require_release(decision):
    if decision["decision"] == "hold":
        raise ValueError(f"{decision['source']}: {decision['reason']} {decision['field']}")

with pytest.raises(ValueError, match="missing_height.csv: missing_column height_cm") as missing:
    require_release(decisions[1])
with pytest.raises(ValueError, match="bad_values.csv: out_of_bounds weight_kg") as invalid:
    require_release(decisions[2])
print(missing.value)
print(invalid.value)
require_release(decisions[0])
```

The two malformed batches each hold ten rows. The released intake has 50. Pass the category boundaries explicitly and return a new table. Can the caller still inspect the original columns?

```python
def calculate_bmi(df, thresholds):
    height_m = pd.to_numeric(df["height_cm"]) / 100
    bmi = (pd.to_numeric(df["weight_kg"]) / height_m**2).round(1)
    category = pd.cut(
        bmi, right=False,
        bins=[0, thresholds["underweight"], thresholds["normal"],
              thresholds["overweight"], float("inf")],
        labels=["Underweight", "Normal", "Overweight", "Obese"],
    )
    return df.assign(bmi=bmi, bmi_category=category)

intake = batches[source]
log.info("Calculating BMI for %d rows", len(intake))
results = calculate_bmi(intake, config["bmi_thresholds"])
assert "bmi" not in intake
display(results[["patient_id", "height_cm", "weight_kg", "bmi", "bmi_category"]].head())
```

## Does P001 count at 29.2?

Change only the reporting cutoff. Category boundaries stay fixed. Count **rounded** BMI values strictly above each limit.

```python
summaries = []
for cutoff in config["report_cutoffs"]:
    count = int((results["bmi"] > cutoff).sum())
    summaries.append({"cutoff": cutoff, "count_above": count})
    log.info("%d rows above %g", count, cutoff)

summary = pd.DataFrame(summaries)
summary.to_csv("cutoff_summary.csv", index=False)
display(summary)
```

**Checkpoint.** The two counts are 14 above 30 and 16 above 29.2. P001 equals 29.2 and stays out. What happens if you change `>` to `>=`?
