# Demo 3. Decide which collection problem to investigate first

The corrected join found usable sensor segments on 988 of 1,050 diary nights. Noor can assign one follow-up before the next report. Count nights missing usable sensor data and sensor nights missing diary efficiency. Use the larger recorded gap to choose where to start.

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


## Read the settings and execute the same CLI

```python
import yaml

config_path = "03a_config.yaml"
config = yaml.safe_load(Path(config_path).read_text())
display(config["filters"])
subprocess.run([sys.executable, "03a_batch_report.py", "--config", config_path], check=True)
```

## Read both outputs and audit the denominators

```python
from polars.testing import assert_frame_equal

report = pl.read_parquet(config["outputs"]["report_parquet"])
report_csv = pl.read_csv(config["outputs"]["report_csv"], schema_overrides=report.schema)
assert_frame_equal(report, report_csv)
assert report.select((pl.col("n_pairs") <= pl.col("n_nights_with_sensor")).all()).item()
assert report.select((pl.col("n_nights_with_sensor") <= pl.col("n_nights")).all()).item()
display(report)
```

## Account for the nights without paired values

The report counts diary nights, nights with usable sensor segments, and nights that have both diary efficiency and measured SDNN. Check whether any sensor night is missing SDNN before attributing the second gap to the diary.

```python
from runpy import run_path

functions = run_path("03a_batch_report.py")
diary = functions["scan_eligible_diary"](config)
eligible = diary.select(pl.len()).collect(engine="streaming").item()
roster = functions["build_night_roster"](config)
sensor_without_sdnn = roster.select(
    ((pl.col("num_segments") > 0) & pl.col("night_mean_sdnn").is_null()).sum()
).collect(engine="streaming").item()
assert sensor_without_sdnn == 0

n_diary, n_sensor, n_pairs = report.select(
    pl.col("n_nights", "n_nights_with_sensor", "n_pairs").sum()
).row(0)
assert n_diary == eligible
display(pl.DataFrame({
    "status": ["No usable sensor segments", "Sensor data, no diary efficiency", "Both measurements"],
    "nights": [n_diary - n_sensor, n_sensor - n_pairs, n_pairs],
}))
```

```python
coverage = report.group_by("occupation").agg(
    pl.sum("n_nights").alias("Diary nights"),
    pl.sum("n_nights_with_sensor").alias("Nights with sensor"),
    pl.sum("n_pairs").alias("Paired values"),
).sort("occupation")
positions = range(coverage.height)
fig, ax = plt.subplots(figsize=(9, 3))
for offset, name in zip([-0.25, 0.0, 0.25], coverage.columns[1:]):
    ax.bar([i + offset for i in positions], coverage[name], width=0.24, label=name)
ax.set_xticks(list(positions), coverage["occupation"], rotation=20)
ax.set_ylabel("Nights")
ax.legend()
plt.tight_layout()
plt.show()
```

Checkpoint. The 12 report groups account for 1,050 nights. Of those, 62 have no usable sensor segments and 46 have usable sensor data but no diary efficiency. Ask the sensor team to investigate the larger gap first. The correlations describe the 942 paired nights within their respective groups.
