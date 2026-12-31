# Week 02 optional Polars material

## What can a Parquet scan skip?

Parquet stores each column separately within **row groups**. Which groups can the reader skip for a February report?

| Group | Earliest timestamp | Latest timestamp | Decision |
| :--- | :--- | :--- | :--- |
| A | January 1 | January 31 | Skip |
| B | January 31 | March 2 | Read and filter |
| C | March 1 | March 31 | Skip |

Group B’s range allows February readings without guaranteeing any. Sorting by timestamp before writing can narrow those ranges. Partitioning by year helps queries that select one year. Thousands of tiny partitions add overhead for listing files and inspecting metadata.

### How does column layout help the CPU?

![The row layout interleaves fields. The column layout places four blue session IDs together.](media/simd.png)

With **SIMD** (single instruction, multiple data), a processor can compare several adjacent heart rates against one threshold at once.

## SQL on the same lazy input

Which columns does the scan need to return timestamps and heart rates for usable segments?

```python
import polars as pl

sensor = pl.scan_parquet("data/sensor_hrv/*.parquet")
selected = sensor.filter(pl.col("missingness_score") <= 0.35).select("ts_start", "heart_rate")

with pl.SQLContext(sensor=sensor) as context:
    query = context.execute("""
        SELECT ts_start, heart_rate
        FROM sensor
        WHERE missingness_score <= 0.35
    """)
print(selected.explain())
print(query.explain())
```

`SQLContext` registers the scan as the SQL table `sensor`. Both plans need three columns because the filter uses `missingness_score`.

### SQL interview practice: which devices disappeared?

Return one row per assigned device, including devices with zero usable segments.

| Device | Incoming missingness scores | Expected usable segments |
| :--- | :--- | ---: |
| A | 0.10, 0.35 | 2 |
| B | 0.80 | 0 |
| C | No transmissions | 0 |

Why would a `LEFT JOIN` followed by `WHERE missingness_score <= 0.35` lose both B and C?

<details>
<summary>Compare your answer with a solution using a common table expression</summary>

The filter rejects B’s score of 0.80. Device C gets a null score after the join. SQL keeps only rows where the comparison returns true.

```python
assigned = pl.DataFrame({"device_id": ["A", "B", "C"]})
feed = pl.DataFrame({"device_id": ["A", "A", "B"], "missingness_score": [0.10, 0.35, 0.80]})

with pl.SQLContext(assigned=assigned, feed=feed) as context:
    report = context.execute("""
        WITH usable AS (
            SELECT device_id, COUNT(*) AS segments
            FROM feed
            WHERE missingness_score <= 0.35
            GROUP BY device_id
        )
        SELECT a.device_id, COALESCE(u.segments, 0) AS usable_segments
        FROM assigned AS a
        LEFT JOIN usable AS u ON a.device_id = u.device_id
        ORDER BY a.device_id
    """)
print(report.collect())
```

The [common table expression](https://docs.polars.io/user-guide/sql/cte/) gives each assigned device at most one count to match. The left join keeps all three assignments. `COALESCE` supplies zero where the count is missing.

Would B and C need the same troubleshooting call? Count incoming segments before filtering to distinguish poor quality from silence.

</details>

## Why compare the denominator?

Of 100 shopping baskets, 90 contain coffee. Among 20 baskets containing tea, 15 also contain coffee. Does buying tea predict a greater chance of buying coffee?

| Population | Coffee | All baskets | Share |
| --- | ---: | ---: | ---: |
| All purchases | 90 | 100 | 90% |
| Purchases including tea | 15 | 20 | 75% |

The 75% sounds impressive until you see the overall rate. In a diagnosis report, filtering to cases first can hide the population you need for comparison.

*Adapted from DataCooker, Association Pirates, slides 25 and 26.*

## Profile without changing the question

![An illustrative streaming run levels off below the RAM limit while an eager run exceeds it.](media/memory_plateau.svg)

Compare identical inputs, filters and output columns in separate processes. Check that both runs return the same keys and values. Record whether the operating system has already cached the input.

| Question | Measurement |
| :--- | :--- |
| How long did the query take? | Elapsed time through collection or writing |
| How much memory did the process need? | Peak resident memory during the run |
| How large is the collected table? | `result.estimated_size("mb")` |

A global sort may need considerable memory even when the final table has only ten rows.

## Run the batch command locally

Run these Bash commands in a fresh copy of `02/demo` with empty `data` and `outputs` folders. PowerShell users can activate the environment with `.\.venv\Scripts\Activate.ps1`.

```bash
uv venv --python 3.13 --seed
source .venv/bin/activate
uv pip install -r requirements.txt
python generate_demo_data.py --rows 150000 --output-dir data
python 03a_batch_report.py --config 03a_config.yaml
```

Generate synthetic inputs once before running the report. The report resolves YAML paths from the working directory. Expect twelve groups in both `outputs/sleep_hrv_report.parquet` and `outputs/sleep_hrv_report.csv`.
