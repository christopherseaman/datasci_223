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

# Demo 2. Find the 55-night discrepancy

Noor wants to verify the 1,043 covered nights in her draft. The watch records calendar dates, but the diary labels each night by bedtime. Hold the diary roster and quality filter fixed while changing the date key.

Run the cells from the top. The setup downloads missing files and generates the synthetic tables in an empty folder. If Colab asks for a restart, restart and run from the top again.

```python
%pip install -q polars==2.2.0 numpy==2.6.0 PyYAML==6.0.5 Faker==40.83.0 matplotlib==3.11.2
```

```python
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

import matplotlib.pyplot as plt
import polars as pl

base = "https://raw.githubusercontent.com/christopherseaman/datasci_223/3fdf341a01f57ac5c91139e2d32773812dd00916/02/demo"
for name in ["generate_demo_data.py", "data_dictionary.yaml"]:
    if not Path(name).exists():
        with urlopen(f"{base}/{name}", timeout=30) as response:
            Path(name).write_bytes(response.read())

sensor_files = Path("data/sensor_hrv")
available = [
    any(sensor_files.glob("*.parquet")),
    Path("data/sleep_diary.parquet").is_file(),
    Path("data/user_profile.parquet").is_file(),
]
if any(available) and not all(available):
    raise FileNotFoundError("Incomplete wearable dataset. Use a fresh notebook folder.")
if not any(available):
    subprocess.run(
        [sys.executable, "generate_demo_data.py", "--rows", "150000", "--output-dir", "data"],
        check=True,
    )
```

## Test the proposed segment key

Demo 1 saved timestamps and heart rates. Reopen the original feed for device IDs and quality scores.

```python
from datetime import date, datetime

sensor = pl.scan_parquet("data/sensor_hrv/*.parquet")
key_counts = sensor.select(
    pl.len().alias("records"),
    pl.struct("device_id", "ts_start").n_unique().alias("device_times"),
).collect()
display(key_counts)
assert key_counts.row(0) == (150_000, 129_664)
```

The generator samples device times with replacement. Its 150,000 records contain 129,664 distinct device times. Before discarding repeated keys, check whether their measurements agree.

## Assign two dates to each usable overnight record

The synthetic data pairs each watch with one participant by number. For example, `DEV-00023` belongs to `USER-00023`. A real study needs a verified device assignment table.

```python
ts = pl.col("ts_start")
hour = ts.dt.hour()
bedtime = pl.when(hour <= 6).then(ts.dt.offset_by("-1d")).otherwise(ts)
overnight = sensor.filter(
    pl.col("missingness_score") <= 0.35,
    (hour >= 22) | (hour <= 6),
).with_columns(
    pl.col("device_id").str.replace("DEV-", "USER-").alias("user_id"),
    ts.dt.date().alias("calendar_date"),
    bedtime.dt.date().alias("bedtime_date"),
)

examples = pl.col("user_id").is_in(["USER-00000", "USER-00023"])
display(overnight.filter(examples, ts == datetime(2024, 1, 18, 6, 10))
        .select("user_id", "ts_start", "heart_rate", "hrv_sdnn", "calendar_date", "bedtime_date")
        .sort("user_id", "heart_rate").collect())
```

At 06:10, participant 23 has two readings, 44 and 48 bpm. Both records contribute to the nightly mean of SDNN, a measure of heart rate variability. Either record establishes coverage for January 17.

## Compare both keys against the same diary

Apply the January 15 cutoff after assigning dates. That excludes the 137 usable readings from the previous bedtime when calculating corrected coverage.

```python
start = date(2024, 1, 15)
key = ["user_id", "date"]
diary = pl.scan_parquet("data/sleep_diary.parquet").filter(pl.col("date") >= start).select(key)
eligible = diary.select(pl.len()).collect().item()

draft = (overnight.filter(pl.col("calendar_date") >= start)
         .group_by("user_id", pl.col("calendar_date").alias("date"))
         .agg(pl.len().alias("draft_segments")))
nightly = (overnight.filter(pl.col("bedtime_date") >= start)
           .group_by("user_id", pl.col("bedtime_date").alias("date"))
           .agg(pl.len().alias("num_segments"),
                pl.mean("hrv_sdnn").alias("night_mean_sdnn")))

joined = (diary.join(draft, on=key, how="left", validate="1:1")
          .join(nightly, on=key, how="left", validate="1:1"))
print(joined.explain())
```

Find the two aggregations in the plan. Grouping first gives each diary row at most one match per join.

Predict the SQL counts before filling nulls. Which counts all eligible nights, `COUNT(*)` or `COUNT(num_segments)`? Polars lets us query the collected table directly with `roster.sql()`.

```python
roster = joined.collect(engine="streaming")
calendar = pl.col("draft_segments")
corrected = pl.col("num_segments")
counts = roster.sql("""
    SELECT COUNT(*) AS diary_rows,
           COUNT(draft_segments) AS draft_matches,
           COUNT(num_segments) AS bedtime_matches
    FROM nights
""", table_name="nights")
display(counts)
assert counts.row(0) == roster.select(pl.len(), calendar.count(), corrected.count()).row(0)
assert eligible == roster.height == roster.select(pl.struct(key).n_unique()).item()
```

`COUNT(*)` includes all 1,050 nights. `COUNT(num_segments)` skips nulls, so it counts 988 matches. Filling missing counts with zero first would make both SQL counts return 1,050.

## Explain the difference of 55 nights

How many individual nights changed status between the two counts? Polars uses `~` to reverse a condition, so `~after` selects nights missing a bedtime match.

```python
before = calendar.is_not_null()
after = corrected.is_not_null()
changes = roster.select(
    (before & after).sum().alias("Both"),
    (before & ~after).sum().alias("Calendar only"),
    (~before & after).sum().alias("Bedtime only"),
    (~before & ~after).sum().alias("Neither"),
)
display(changes)
both, lost, gained, neither = changes.row(0)
assert (both, lost, gained, neither) == (986, 57, 2, 5)

fig, ax = plt.subplots(figsize=(7, 2))
bars = ax.barh(["Bedtime only", "Calendar only"], [gained, lost])
ax.bar_label(bars, padding=4)
ax.margins(x=0.12)
ax.set_xlabel("Diary nights whose coverage changed")
plt.show()
```

The draft and bedtime counts agree on 986 covered nights and 5 uncovered nights. The correction removes 57 matches and adds 2. That changes 59 nights, even though the total falls by just 55.

```python
changed = roster.filter(before != after).with_columns(corrected.fill_null(0))
display(changed.filter(examples, pl.col("date").is_in([date(2024, 1, 17), date(2024, 1, 18)])))
missing = changed.filter(corrected == 0)
assert missing["night_mean_sdnn"].null_count() == lost
```

Participant 0 loses January 18 because every usable reading that calendar day belongs to January 17. Participant 23 gains January 17 from the following morning. Zero segments leave the mean heart rate variability (`night_mean_sdnn`) missing.

**Checkpoint.** Report 988 covered nights out of 1,050 to Noor. Keep all 62 unmatched diary nights for the final audit.
