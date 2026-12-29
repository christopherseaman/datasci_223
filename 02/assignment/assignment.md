# Assignment 02: Audit a diabetes diagnosis report

Maya Chen can review one site's charts. The draft mixes diagnosis rows and patients. Follow the four tasks in [the handout](README.md) to audit the counts and recommend a site.

## Setup

First run `python generate_test_data.py --size small --output-dir data` in the assignment folder.

```python
from datetime import datetime
from pathlib import Path

import polars as pl
import yaml

with open("config.yaml") as handle:
    config = yaml.safe_load(handle)

data = config["data"]
outputs = config["outputs"]
minimum = config["processing"]["min_patients_per_site"]
```

## 1. Find the diagnosis records

```python
start_date = datetime.fromisoformat(data["start_date"])

# TODO Task 1. Scan the four Parquet tables and display their schemas.
# Parse event_ts and keep in-window ICD-10-CM events.
```

## 2. Check what the draft counted

```python
prefix = data["diabetes_prefix"]

# TODO Task 2. Group by the event's site and count rows and distinct patients.
# Count the same two measures in the subset with the configured prefix.
# Display the evidence table and save it to outputs["dx_evidence_csv"].
```

## 3. Release the report

```python
# TODO Task 3. Apply the configured minimum to distinct patients seen.
# Add the site details, calculate the fraction, and write both report formats.
```

## 4. Choose a site

```python
# TODO Task 4. Choose the highest unrounded fraction, using site_id to break ties.
# Save the site's ID, diabetes patient count, and denominator to outputs["review_site_csv"].
```

## Check your work

```python
from check_assignment import run_checks

result = run_checks()
```
