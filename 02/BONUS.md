# Week 02 optional Polars material

## Skipping Parquet row groups

Parquet stores each column separately within **row groups**. A February filter can rule out groups A and C from their date ranges.

| Group | Earliest timestamp | Latest timestamp | Decision |
| :--- | :--- | :--- | :--- |
| A | January 1 | January 31 | Skip |
| B | January 31 | March 2 | Read and filter |
| C | March 1 | March 31 | Skip |

Group B’s range allows February readings without guaranteeing any. Sorting by timestamp before writing can narrow those ranges. Partitioning by year helps queries that select one year. Thousands of tiny partitions add overhead for listing files and inspecting metadata.

### Column layout and the CPU

![The row layout interleaves fields. The column layout places four blue session IDs together.](media/simd.png)

With **SIMD** (single instruction, multiple data), a processor can compare several adjacent heart rates against one threshold at once.

## SQL on the same lazy input

The filter requires a quality score alongside the two output columns, timestamp and heart rate.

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

### SQL interview practice: keeping devices with zero usable segments

The device roster defines the population. Each device gets one result row, including devices with zero usable segments.

| Device | Incoming missingness scores | Expected usable segments |
| :--- | :--- | ---: |
| A | 0.10, 0.35 | 2 |
| B | 0.80 | 0 |
| C | No transmissions | 0 |

A `LEFT JOIN` followed by `WHERE missingness_score <= 0.35` loses both B and C.

<details>
<summary>Preserve the roster with a common table expression</summary>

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

Count incoming segments before filtering to distinguish B's poor quality from C's silence.

</details>

## Choosing the denominator

Of 100 shopping baskets, 90 contain coffee. Among 20 baskets containing tea, 15 also contain coffee.

| Population | Coffee | All baskets | Share |
| --- | ---: | ---: | ---: |
| All purchases | 90 | 100 | 90% |
| Purchases including tea | 15 | 20 | 75% |

The 75% sounds impressive until you see the overall rate. In a diagnosis report, filtering to cases first can hide the population you need for comparison.

*Adapted from DataCooker, Association Pirates, slides 25 and 26.*

## Profile without changing the question

![An illustrative streaming run levels off below the RAM limit while an eager run exceeds it.](media/memory_plateau.svg)

Compare identical inputs, filters and output columns in separate processes. Check that both runs return the same keys and values. Record whether the operating system has already cached the input.

| Quantity | Measurement |
| :--- | :--- |
| Query duration | Elapsed time through collection or writing |
| Process memory use | Peak resident memory during the run |
| Collected table size | `result.estimated_size("mb")` |

A global sort may need considerable memory even when the final table has only ten rows.

## Run the batch command locally

Run these commands in a fresh copy of `02/demo`. The project pins Python 3.13 and Polars 2.2.0.

```bash
uv sync --frozen
uv run python generate_demo_data.py --rows 150000 --output-dir data
uv run python 03a_batch_report.py --config 03a_config.yaml
```

Generate synthetic inputs once before running the report. The report resolves YAML paths from the working directory. Expect twelve groups in both `outputs/sleep_hrv_report.parquet` and `outputs/sleep_hrv_report.csv`.
