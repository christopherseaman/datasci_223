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
for filename in outputs.values():
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
```

## 1. Find the diagnosis records

```python
start_date = datetime.fromisoformat(data["start_date"])
patients = pl.scan_parquet(data["patients_path"])
sites = pl.scan_parquet(data["sites_path"])
events = pl.scan_parquet(data["events_path"])
icd10 = pl.scan_parquet(data["icd10_path"])

for name, table in {"patients": patients, "sites": sites, "events": events, "codes": icd10}.items():
    print(name, table.collect_schema())

dx_events = (
    events.with_columns(pl.col("event_ts").str.to_datetime(strict=False))
    .filter(
        (pl.col("event_ts") >= start_date)
        & (pl.col("record_type") == "ICD-10-CM")
    )
)
```

## 2. Check what the draft counted

A matching diagnosis row counts towards `diabetes_rows`. A patient can contribute several such rows and still count once in `diabetes_patients`.

```python
prefix = data["diabetes_prefix"]
matches = pl.col("code").str.starts_with(prefix)
site_evidence = (
    dx_events.group_by("site_id")
    .agg(
        pl.len().alias("diagnosis_rows"),
        pl.col("patient_id").n_unique().alias("patients_seen"),
        matches.sum().alias("diabetes_rows"),
        pl.col("patient_id").filter(matches).n_unique().alias("diabetes_patients"),
    )
    .sort("site_id")
    .collect(engine="streaming")
)
site_evidence.write_csv(outputs["dx_evidence_csv"])
display(site_evidence)
```

## 3. Release the report

```python
report = (
    site_evidence.lazy()
    .filter(pl.col("patients_seen") >= minimum)
    .join(sites.select("site_id", "site_name", "site_type"), on="site_id", how="left")
    .with_columns(
        (pl.col("diabetes_patients") / pl.col("patients_seen")).alias("diabetes_prevalence")
    )
    .select(
        "site_id", "site_name", "site_type", "patients_seen",
        "diabetes_patients", "diabetes_prevalence",
    )
    .sort("site_id")
    .collect(engine="streaming")
)
report.write_parquet(outputs["dx_summary_parquet"])
report.write_csv(outputs["dx_summary_csv"])
display(report)
```

## 4. Choose a site

```python
review = (
    report.sort(["diabetes_prevalence", "site_id"], descending=[True, False])
    .head(1)
    .select("site_id", "diabetes_patients", "patients_seen")
)
review.write_csv(outputs["review_site_csv"])
display(review)
```

In the standard sample, SITE-005 leads with 815 recorded cases among 2,161 patients seen. SITE-002 has more recorded cases and a lower fraction.
