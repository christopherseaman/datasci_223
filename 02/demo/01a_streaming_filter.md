# Demo 1. Audit the wearable feed behind the draft

Noor's draft says 1,043 of 1,050 diary nights have usable sensor data. Before she clears the report, check what the wearable feed actually counts. Keep segments from January 15 onward with a missingness score of 0.35 or less. Inspect the first hours of January 15 before deciding how those segments link to the diary.

Run this notebook from top to bottom in Colab or local Jupyter. It installs the demo dependencies. When the source files are absent, it fetches them and generates the synthetic wearable tables locally.

```python
%pip install -q "polars==1.35.2" "numpy>=1.26,<3" "PyYAML>=6,<7" "Faker>=20,<41"
```

```python
from os import environ
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

import polars as pl

upstream = "https://raw.githubusercontent.com/christopherseaman/datasci_223"
published = f"{upstream}/main/02/demo"
original_inputs = f"{upstream}/cb57dc999520373c63f206d9b80152dc0a69b8e8/02/demo"
assets = {
    "generate_demo_data.py": published,
    "data_dictionary.yaml": original_inputs,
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


## Size the input before deciding how to read it

Decode 10,000 rows from the first Parquet part. Scale the DataFrame size by the full row count and compare that estimate with the total size of the compressed files.

```python
parts = sorted(sensor_files.glob("*.parquet"))
sample = pl.read_parquet(parts[0], n_rows=10_000)
sensor = pl.scan_parquet("data/sensor_hrv/*.parquet")
n_input = sensor.select(pl.len()).collect(engine="streaming").item()

disk_bytes = sum(part.stat().st_size for part in parts)
decoded_bytes = sample.estimated_size() * n_input / sample.height
display(pl.DataFrame({
    "size": ["Compressed files", "Decoded full table (estimated)"],
    "MiB": [round(disk_bytes / 1024**2, 2), round(decoded_bytes / 1024**2, 2)],
}))
```

The estimate depends on how representative the sampled rows are. It describes the decoded input alone. A join or a sort can require additional memory. The teaching feed fits in RAM. For a larger feed, keep the same lazy plan and inspect its projection and filter before choosing what to collect.

## Scan and inspect

```python
from datetime import datetime

print(sensor.collect_schema())
after_cutoff = sensor.filter(pl.col("ts_start") >= datetime(2024, 1, 15))
selected = after_cutoff.filter(pl.col("missingness_score") <= 0.35).select(
    "ts_start", "heart_rate"
)
print(selected.explain())
```

Locate the projection and the filter in the optimized scan. The plan uses three source columns, including the quality score, and keeps two in the output. Collect counts before and after the filters.

```python
n_after_cutoff = after_cutoff.select(pl.len()).collect(engine="streaming").item()
n_selected = selected.select(pl.len()).collect(engine="streaming").item()
first_morning = (
    selected.filter(pl.col("ts_start") < datetime(2024, 1, 15, 7))
    .select(pl.len())
    .collect(engine="streaming")
    .item()
)
display(pl.DataFrame({
    "stage": ["Full feed", "From January 15", "Pass quality check", "First morning only"],
    "segments": [n_input, n_after_cutoff, n_selected, first_morning],
}))
```

The sample has 150,000 segments. Of the 89,983 after the cutoff, 58,865 pass the quality check. The first morning contributes 137 usable segments. The diary uses the date when a participant went to bed. The 137 segments arrived after midnight, during nights that started on January 14.

Write the filtered segment extract without collecting all its rows into a DataFrame.

```python
path = "outputs/selected_heart_rates.parquet"
selected.sink_parquet(path)
extract = pl.scan_parquet(path)
assert extract.collect_schema().names() == ["ts_start", "heart_rate"]
assert extract.select(pl.len()).collect(engine="streaming").item() == n_selected
```

Checkpoint. Verify that the extract contains 58,865 segments and two columns. Mark the 137 early-morning segments as a reason to check the draft's date key before reporting night coverage.
