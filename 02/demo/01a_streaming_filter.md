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

# Demo 1. Audit the wearable feed behind the draft

Noor's draft says 1,043 of 1,050 diary nights have usable sensor data. Before she clears the report, check what the wearable feed actually counts. Keep segments from January 15 onward with a missingness score of 0.35 or less. Inspect the first hours of January 15 before deciding how those segments link to the diary.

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

The files occupy about 5.8 MiB. The sample suggests about 16 MiB for the full decoded table. That estimate assumes the first 10,000 rows are representative. A join or a sort can require additional memory.

## Scan and inspect

Noor wants just the timestamp and heart rate for readings that pass both filters. Predict how many of the 14 columns Polars needs to read.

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
stages = ["Full feed", "From January 15", "Pass quality check"]
counts = [n_input, n_after_cutoff, n_selected]
fig, ax = plt.subplots(figsize=(7, 2.4))
bars = ax.barh(stages, counts, color=["#536578", "#226b97", "#087866"])
ax.bar_label(bars, labels=[f"{n:,}" for n in counts], padding=4)
ax.invert_yaxis()
ax.set_xlabel("Sensor records remaining")
ax.margins(x=0.2)
plt.tight_layout()
plt.show()
print("Usable records before 07:00 on January 15:", first_morning)
assert counts == [150_000, 89_983, 58_865] and first_morning == 137
```

Of the 89,983 records from January 15 onward, 58,865 pass the quality check. The 137 early morning readings are part of that total. The diary uses the date when a participant went to bed, so those readings belong to January 14.

Write the filtered segment extract without collecting all its rows into a DataFrame.

```python
Path("outputs").mkdir(exist_ok=True)
path = "outputs/selected_heart_rates.parquet"
selected.sink_parquet(path)
extract = pl.scan_parquet(path)
assert extract.collect_schema().names() == ["ts_start", "heart_rate"]
assert extract.select(pl.len()).collect(engine="streaming").item() == n_selected
display(extract.head(5).collect())
```

**Checkpoint.** The file contains 58,865 records and two columns. Can Noor use it to count nights for each participant? Identify the missing field and explain why the 137 early morning readings complicate the count.
