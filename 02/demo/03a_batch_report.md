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

# Demo 3. Decide which collection problem to investigate first

Noor can assign one team to investigate before the next report. The corrected join found usable watch data on 988 of 1,050 diary nights. Compare missing sensor coverage with missing diary efficiency on sensor nights. Check whether the final partial night changes which team should investigate first.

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
for name in ["generate_demo_data.py", "data_dictionary.yaml", "03a_batch_report.py", "03a_config.yaml"]:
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

## Run the report with the supplied settings

Check the bedtime cutoff, quality rule and hours in the YAML file. The script prints its query plan before writing both files.

```python
import yaml

config_path = Path("03a_config.yaml")
config = yaml.safe_load(config_path.read_text())
display(config["filters"])
command = [sys.executable, "03a_batch_report.py", "--config"]
_ = subprocess.run([*command, config_path], check=True)
```

## Check the files against each other

Both files could agree even if the script dropped an entire group. Check the saved counts against the source records next.

```python
from polars.testing import assert_frame_equal

report = pl.read_parquet(config["outputs"]["report_parquet"])
report_csv = pl.read_csv(config["outputs"]["report_csv"], schema_overrides=report.schema)
assert_frame_equal(report, report_csv)
groups = ["occupation", "gender"]
counts = ["n_nights", "n_nights_with_sensor", "n_pairs"]
display(report.select(groups + counts))
```

## Recount nights from the diary and watch

The diary defines which nights count toward the report. Count SDNN measurements for each participant and bedtime date. SDNN measures variation in the intervals between normal heartbeats.

```python
from datetime import date

inputs = config["inputs"]
filters = config["filters"]
hours = filters["night_hours"]
diary = pl.read_parquet(inputs["sleep_parquet"]).filter(
    pl.col("date") >= date.fromisoformat(filters["start_date"])
)
profiles = pl.read_parquet(inputs["users_parquet"])
sensor = pl.scan_parquet(inputs["sensor_parquet"])
ts = pl.col("ts_start")
hour = ts.dt.hour()
shift_hours = hours["end"] + 1
nightly = (
    sensor.filter(
        pl.col("missingness_score") <= filters["missingness_max"],
        (hour >= hours["start"]) | (hour <= hours["end"]),
    )
    .group_by(
        pl.col("device_id").str.replace("DEV-", "USER-").alias("user_id"),
        ts.dt.offset_by(f"-{shift_hours}h").dt.date().alias("date"),
    )
    .agg(pl.col("hrv_sdnn").count().alias("sdnn_values"))
    .collect(engine="streaming")
)
assert nightly["sdnn_values"].min() > 0
```

Subtracting seven hours puts segments from 22:00 through 06:59 on one date. Every usable sensor night has at least one SDNN measurement. After the left join, only unmatched nights have a null count.

```python
audit = (
    diary.join(profiles, on="user_id", how="left", validate="m:1")
    .join(nightly, on=["user_id", "date"], how="left", validate="1:1")
)
matched = pl.col("sdnn_values").is_not_null()
recount = audit.group_by(groups).agg(
    pl.len().alias("n_nights"),
    pl.col("sdnn_values").count().alias("n_nights_with_sensor"),
    pl.col("sleep_efficiency").filter(matched).count().alias("n_pairs"),
).sort(groups)
assert_frame_equal(recount, report.select(groups + counts))
display(recount.select(counts).sum())
assert report.height == 12
assert recount.select(counts).sum().row(0) == (1_050, 988, 942)
```

The 12 groups cover 1,050 diary nights. Of 988 nights with usable watch data, 942 also have diary efficiency. Each correlation uses the pairs within its own group.

## Check one reported mean

Does the efficiency average use only the paired nights? Compare the Graduate, Female row with the original diary values.

```python
from math import isclose

sample = (pl.col("occupation") == "Graduate") & (pl.col("gender") == "Female")
efficiency = audit.filter(sample)["sleep_efficiency"]
saved = report.filter(sample)["avg_sleep_efficiency"].item()
print("Recorded values:", efficiency.count(), "Mean:", efficiency.mean(), "Saved:", saved)
print("Paired nights only:", audit.filter(sample & matched)["sleep_efficiency"].mean())
assert isclose(efficiency.mean(), saved)
```

The mean is 98% across 40 recorded values. Restricting the average to 37 pairs raises it to 98.11%.

## Check the last night before choosing a follow-up

```python
last_date = diary["date"].max()
print("Last bedtime date:", last_date)
print("Last segment starts:", sensor.select(ts.max()).collect().item())
```

The watch feed ends February 4 at 23:55. The final diary night includes hours through February 5 at 06:59. Missing morning readings could change the comparison.

Predict which collection problem will be larger without February 4. Move the start date to February 4 in a temporary copy. This isolates the final night and preserves the original report.

```python
from tempfile import TemporaryDirectory

with TemporaryDirectory() as folder:
    trial = yaml.safe_load(config_path.read_text())
    trial["filters"]["start_date"] = last_date.isoformat()
    trial["outputs"] = {
        "report_parquet": f"{folder}/last.parquet",
        "report_csv": f"{folder}/last.csv",
    }
    trial_path = Path(folder) / "last.yaml"
    trial_path.write_text(yaml.safe_dump(trial))
    subprocess.run([*command, trial_path], check=True, stdout=subprocess.DEVNULL)
    last = pl.read_parquet(trial["outputs"]["report_parquet"])
assert last["n_nights"].sum() == diary.filter(pl.col("date") == last_date).height
```

Subtract the final night's gaps from the original totals. A missing sensor night counts once, even when diary efficiency is also missing.

```python
def gaps(table):
    nights, sensor_nights, pairs = table.select(counts).sum().row(0)
    return [nights - sensor_nights, sensor_nights - pairs]

all_gaps = gaps(report)
earlier_gaps = [total - final for total, final in zip(all_gaps, gaps(last))]
assert all_gaps == [62, 46] and earlier_gaps == [59, 44]
fig, ax = plt.subplots(figsize=(8, 3))
ax.bar_label(ax.barh([1.2, 0.2], all_gaps, height=0.35, label="All dates"), padding=3)
ax.bar_label(ax.barh([0.8, -0.2], earlier_gaps, height=0.35, label="Through Feb 3"), padding=3)
ax.set_yticks([1, 0], ["No usable sensor data", "Sensor data, no diary efficiency"])
ax.set_xlabel("Diary nights")
ax.margins(x=0.12)
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
plt.tight_layout()
plt.show()
```

**Checkpoint.** Recommend that Noor contact the sensor team first. The original report shows 62 sensor gaps versus 46 missing diary values on sensor nights. Excluding the partial night leaves 59 versus 44. The priority stays the same.
