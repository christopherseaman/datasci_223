# Week 02 optional Polars material

## Parquet layout and engine limits

Parquet stores column values in row groups. A projection can read only the columns it needs. A predicate can prune row groups when available metadata proves that no row in a group qualifies. Many tiny files can make listing and metadata overhead dominate. A global sort may need to track a much larger buffer than a filter. Examine the plan and measure peak memory before concluding a workload fits.

![Comparison of memory use relative to dataset size](media/memory_plateau.svg)

## SQL on the same lazy input

Polars SQL can express the same projection and predicate as the expression API. The context registers the lazy scan and returns another lazy plan by default.

```python
import polars as pl

sensor = pl.scan_parquet("data/sensor_hrv/*.parquet")
with pl.SQLContext(sensor=sensor) as context:
    query = context.execute("""
        SELECT ts_start, heart_rate
        FROM sensor
        WHERE missingness_score <= 0.35
    """)
print(query.explain())
```

## Profile without changing the question

Compare runs using the same files, selected columns, report filters and output format. Record whether the input is already cached. Wall-clock time, peak memory and result counts answer different questions. Inspect peak memory separately from the size of the result DataFrame. Use `estimated_size` for the latter.

## Run the batch command locally

From the repository's `02/demo` directory, create a Python 3.12 environment and install `requirements.txt`. Generate fresh synthetic inputs once, then run the same CLI the notebook uses.

```bash
python generate_demo_data.py --rows 150000 --output-dir data
python 03a_batch_report.py --config 03a_config.yaml
```

Use an empty data directory when generating inputs. The report command uses the paths in the YAML relative to its working directory.
