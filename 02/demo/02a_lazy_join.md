# Demo 2. Find the 55-night discrepancy

The first morning includes 137 usable segments from the previous bedtime. Noor's draft groups them by the calendar date on the watch. Change the key while holding the diary roster and quality filter fixed. Check whether the draft's 1,043 sensor nights survive.

Run this notebook from top to bottom in Colab or local Jupyter. It installs the demo dependencies. When the source files are absent, it fetches them and generates the synthetic wearable tables locally.

```python
%pip install -q "polars==1.35.2" "numpy>=1.26,<3" "PyYAML>=6,<7" "Faker>=20,<41" "matplotlib>=3.9,<4"
```

```python
from os import environ
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

import matplotlib.pyplot as plt
import polars as pl

upstream = "https://raw.githubusercontent.com/christopherseaman/datasci_223"
published = f"{upstream}/main/02/demo"
original_inputs = f"{upstream}/cb57dc999520373c63f206d9b80152dc0a69b8e8/02/demo"
assets = {
    "generate_demo_data.py": published,
    "data_dictionary.yaml": original_inputs,
    "03a_batch_report.py": published,
    "03a_config.yaml": published,
}

for filename, release in assets.items():
    path = Path(filename)
    if not path.exists():
        with urlopen(f"{environ.get('DATASCI_223_DEMO_URL', release)}/{filename}", timeout=30) as response:
            path.write_bytes(response.read())

sensor_files = Path("data/sensor_hrv")
available = [
    any(sensor_files.glob("*.parquet")),
    Path("data/sleep_diary.parquet").is_file(),
    Path("data/user_profile.parquet").is_file(),
]
if any(available) and not all(available):
    raise FileNotFoundError("The local wearable dataset is incomplete. Use a fresh notebook folder.")
if not any(available):
    subprocess.run(
        [sys.executable, "generate_demo_data.py", "--rows", "150000", "--output-dir", "data"],
        check=True,
    )

Path("outputs").mkdir(exist_ok=True)
```


## Check the calendar mapping

Predict which timestamps fall before the January 15 bedtime cutoff. Two readings separated by five minutes can have different calendar dates and belong to the same bedtime.

```python
from datetime import date, datetime

sample = pl.DataFrame({"ts_start": [
    datetime(2024, 1, 15, 0, 20),
    datetime(2024, 1, 15, 23, 58), datetime(2024, 1, 16, 0, 3)
]})
ts = pl.col("ts_start")
keys = sample.with_columns(
    ts.dt.date().alias("calendar_date"),
    pl.when(ts.dt.hour() <= 6).then(ts.dt.offset_by("-1d").dt.date())
    .otherwise(ts.dt.date()).alias("bedtime_date"),
).with_columns((pl.col("bedtime_date") >= date(2024, 1, 15)).alias("eligible"))
display(keys)
assert keys["eligible"].to_list() == [False, True, True]
```

## Reproduce the draft

Count eligible nights directly from the diary. Then attach one sensor summary per participant and calendar date using the draft's key.

```python
from runpy import run_path
import yaml

functions = run_path("03a_batch_report.py")
config = yaml.safe_load(Path("03a_config.yaml").read_text())
diary = functions["scan_eligible_diary"](config)
eligible = diary.select(pl.len()).collect(engine="streaming").item()
calendar_nights = functions["summarize_sensor_nights"](config, ts.dt.date())
draft = diary.join(calendar_nights, on=["user_id", "date"], how="left", validate="1:1")
draft_with_sensor = draft.select(pl.col("num_segments").is_not_null().sum()).collect().item()
print(f"Draft coverage: {draft_with_sensor:,} of {eligible:,} diary nights")
```

The draft finds 1,043 matches. The [report script](https://github.com/christopherseaman/datasci_223/blob/main/02/demo/03a_batch_report.py) applies the same bedtime rule as the example. Find both left joins in the plan and check which table supplies the rows each join must preserve.

```python
roster = functions["build_night_roster"](config)
print(roster.explain())
```

```python
counts = roster.select(
    pl.len().alias("eligible"),
    pl.struct("user_id", "date").n_unique().alias("unique_nights"),
    (pl.col("num_segments") > 0).sum().alias("with_sensor"),
    (pl.col("num_segments") == 0).sum().alias("without_sensor"),
).collect(engine="streaming")
display(counts)
row = counts.row(0, named=True)
assert eligible == row["eligible"] == row["unique_nights"]
assert eligible == row["with_sensor"] + row["without_sensor"]
missing = roster.filter(pl.col("num_segments") == 0).select(
    "user_id", "date", "num_segments", "night_mean_sdnn"
).limit(5).collect(engine="streaming")
assert missing["night_mean_sdnn"].null_count() == missing.height
display(missing)
plt.bar(["Draft date key", "Bedtime key"],
        [draft_with_sensor, row["with_sensor"]], label="Usable sensor data")
without_sensor = [eligible - draft_with_sensor, row["without_sensor"]]
missing_bars = plt.bar(["Draft date key", "Bedtime key"], without_sensor,
                       bottom=[draft_with_sensor, row["with_sensor"]],
                       label="Without usable sensor data")
plt.bar_label(missing_bars, labels=without_sensor, padding=3)
plt.margins(y=0.1)
plt.ylabel("Eligible diary nights")
plt.legend()
plt.show()
```

Checkpoint. The corrected count is 988 matches out of 1,050 diary nights. The draft understated the number of diary-only nights by 55, from 62 down to 7. An inner join with the correct key would drop all 62 diary-only nights. Keep them, and send both counts to Noor so she can check how many nights also have diary efficiency recorded.
