# 02: Scaling Tabular Workflows with Polars ⚡

## Links & Self-Guided Review

- [Polars User Guide](https://docs.polars.io/user-guide/) · [Query optimizations](https://docs.polars.io/user-guide/lazy/optimizations/) · [Streaming](https://docs.polars.io/user-guide/concepts/streaming/)
- [BONUS: SQL interview practice, Parquet layout, profiling and local setup](BONUS.md)

<details>
<summary>Storage, CSV imports and performance</summary>

- [Apache Arrow](https://arrow.apache.org/overview/) explains how columns sit in memory.
- [Parquet file layout](https://parquet.apache.org/docs/file-format/) shows how readers locate columns on disk.
- [Polars CSV options](https://docs.polars.io/api/python/stable/reference/api/polars.scan_csv.html) cover dates, missing values and schema overrides.
- [SQL on pandas with DuckDB](https://duckdb.org/2021/05/14/sql-on-pandas.html#joins) compares where different approaches filter records before joining.

</details>

## Why Memory Limits Sneak Up On Us

A colleague wants monthly heart rate summaries for UCSF and ZSFG during 2024. Then comes a second request.

> Could you also send me all the readings behind those numbers?

Same files, same filters, same laptop. The first result has at most 24 rows. The second could crash the notebook.

### Laptop specs vs dataset footprints

| Example dataset | On disk | Estimated in memory | Fits in 16 GB? |
| --- | ---: | ---: | --- |
| Intake forms (CSV) | 250 MB | 1.2 GB | Yes |
| Longitudinal vitals (CSV) | 6 GB | 14 GB | Borderline |
| EHR encounter log (CSV) | 18 GB | 42 GB | No |
| Imaging metadata (Parquet) | 9 GB | 9 GB | Depends on the operation |
| Claims archive (Parquet) | 120 GB | Depends on columns and types | What needs to fit? |

![A 6 GB file expands to 14 GB. A temporary copy can push the same analysis beyond 16 GB.](media/memory_budget.svg)

Decoding text and decompressing columns change the table's size. A join may need space for both tables and all their matches. That **peak memory** can dwarf the final result.

<details>
<summary>How much space does a string take in pandas 3?</summary>

A CSV contains `UCSF` and `ZSFG` repeated 5,000 times each. Both columns below display the dtype `str`.

| String storage | `s.memory_usage(index=False, deep=True)` |
| --- | ---: |
| Python | 530,000 bytes |
| PyArrow | 120,000 bytes |

Measured with Python 3.13, pandas 3.0.5 and PyArrow 25. The [pandas string default](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html) depends on the installed packages. These figures cover one column.

</details>

#### Warning signs you are hitting RAM limits

- `top` or Activity Monitor shows Python approaching total RAM.
- Fans spin, everything slows down and disk swap spikes.
- Python raises `MemoryError` or the operating system kills the kernel before Python can respond.

#### Quick pivot when pandas struggles

1. Check `du -sh data/` and leave room for other applications.
2. Try `usecols`, Parquet filters or chunks for independent batches.
3. For repeated scans and joins, let Polars plan the calculation before loading the records.

## Polars Essentials

### Columnar storage

![Row storage keeps each record together. Columnar storage groups values of the same field.](media/columnar.png)

A CSV reader works through lines of text. Parquet stores chunks of each column together. A query that only needs heart rates can leave a long notes column on disk.

Parquet divides records into **row groups**. Which groups can a January report skip?

| Group | Earliest reading | Latest reading | Decision |
| --- | --- | --- | --- |
| A | December 1 | December 31 | Skip |
| B | December 31 | January 12 | Read and filter |
| C | January 13 | February 2 | Read and filter |
| D | February 3 | February 28 | Skip |

With suitable statistics the reader can rule out A and D. A CSV filter can discard unwanted rows early while still reading through the file.

### Three objects worth knowing

| Object | What it represents | Example |
| --- | --- | --- |
| `DataFrame` | Data in memory | `pl.DataFrame({"heart_rate": [70, 80]})` |
| `LazyFrame` | A plan for obtaining a result | `pl.scan_parquet("vitals.parquet")` |
| `Expr` | A calculation on columns | `pl.col("heart_rate").mean()` |

An **eager** operation runs immediately. A **lazy** operation adds to the plan. Polars uses explicit columns for keys. Expressions let its engine work on whole columns without a Python loop over records.

#### Code Snippet: Try an expression on a small table

```python
import polars as pl

check = pl.DataFrame({"heart_rate": [70, 80, None]})
hr = pl.col("heart_rate")
check.select(hr.mean().alias("mean_hr"), hr.null_count().alias("missing"))
```

The mean is 75. One reading is missing. The same expressions work on a lazy scan.

#### Reference Card: pandas → Polars

| Task | pandas | Polars |
| --- | --- | --- |
| Read immediately | `pd.read_csv(path)` | `pl.read_csv(path)` |
| Prepare a scan | No direct equivalent | `pl.scan_csv(path)` |
| Choose columns | `df[["age"]]` | `df.select("age")` |
| Filter rows | `df[df.age > 65]` | `df.filter(pl.col("age") > 65)` |
| Add a column | `df.assign(bmi=...)` | `df.with_columns(expr.alias("bmi"))` |
| Aggregate | `df.groupby("site").agg(...)` | `df.group_by("site").agg(...)` |
| Match records | `df.merge(dim, on="id")` | `df.join(dim, on="id")` |

### `scan_csv` and `scan_parquet`

A wildcard like `*.parquet` matches multiple files. Inspect the schema before assuming their types.

```python
vitals = pl.scan_parquet("data/vitals/*.parquet")
events = pl.scan_csv("events.csv", schema_overrides={"patient_id": pl.String})
print(vitals.collect_schema())
```

`collect_schema()` resolves column names and types. A CSV reader can infer integers from early records and fail on `A103` later. String IDs also preserve leading zeros.

### `select()` and `filter()`

Which columns does Polars need for our colleague's detailed extract?

![The scan uses five of six columns. Facility supplies a filter, four columns reach the extract and notes stay on disk.](media/vitals_projection.svg)

#### Code Snippet: Projection and predicate pushdown

```python
in_scope = vitals.filter(
    pl.col("facility").is_in(["UCSF", "ZSFG"]),
    pl.col("timestamp") >= pl.datetime(2024, 1, 1),
    pl.col("timestamp") < pl.datetime(2025, 1, 1),
)
extract = in_scope.select("patient_id", "timestamp", "heart_rate", "bmi")
print(extract.explain())
```

`explain()` shows the optimized plan. Look for these lines in the scan.

```text
Parquet SCAN [vitals.parquet]
PROJECT 5/6 COLUMNS
SELECTION: ... facility ... timestamp ...
```

- **Projection pushdown** reads just the five columns needed by the query.
- **Predicate pushdown** moves the filters toward the scan.
- `facility` helps choose rows, then disappears from the extract. Keep `in_scope` for the monthly report.

Selecting the four output columns first hides `facility` from the filter. Polars raises `ColumnNotFoundError` while planning.

### `with_columns()` and expression helpers

`with_columns()` replaces any column sharing a new expression's name. Without the alias below, Polars writes BMI into `weight_kg`. Someone weighing 80 kg at 2 metres suddenly weighs 20 kg!

```python
bmi = pl.col("weight_kg") / pl.col("height_m")**2
intake.with_columns(bmi.alias("bmi"))
```

| Need | Expression |
| --- | --- |
| Parse timestamp text once | `pl.col("timestamp").str.to_datetime()` |
| Extract an hour from a datetime | `pl.col("ts_start").dt.hour()` |
| Check a range including endpoints | `pl.col("hour").is_between(0, 6)` |
| Convert a measurement | `pl.col("bmi").cast(pl.Float32)` |
| Flag a value for review | `(pl.col("bmi") > 70).alias("check_bmi")` |

If `try_parse_dates=True` already produced a datetime, use `.dt` directly. Keep the original measurements. Clipping a BMI of 82 to 70 hides the value that deserved inspection.

### `collect()` and `sink_parquet()`

[Streaming](https://docs.polars.io/user-guide/concepts/streaming/) lets Polars process batches. A collected result still needs room in memory.

| Requested result | Method | Where the result goes |
| --- | --- | --- |
| First 20 readings | `extract.head(20).collect()` | Small preview |
| Number of rows | `extract.select(pl.len()).collect().item()` | One number |
| Small report | `query.collect(engine="streaming")` | DataFrame |
| All qualifying readings | `extract.sink_parquet(path)` | File on disk |

#### Code Snippet: Columnar handoff

```python
extract.sink_parquet("readings.parquet")
saved = pl.scan_parquet("readings.parquet")
print(saved.collect_schema())
print(saved.select(pl.len()).collect().item())
```

For a large CSV conversion, use `pl.scan_csv(path).sink_parquet(destination)`. Each separate collection or sink can run the plan again.

![A clinician worries about the sheer number of measurements and the patient's family history of having a family.](media/xkcd_health_data.png)

## LIVE DEMO!

[Audit the wearable feed in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/02/demo/01a_streaming_filter.ipynb)

## Counting, Grouping and Joining at Scale

### What does one row represent?

The wearable extract has one row per segment. Noor wants to count **nights** with usable data. Name the **grain**, the unit of observation in each table.

| Table | One row per | Candidate key |
| --- | --- | --- |
| `user_profile` | Participant | `user_id` |
| `sleep_diary` | Participant and bedtime date | `user_id, date` |
| `sensor_hrv` | Five minute segment | `device_id, ts_start` |
| `encounters` | Visit | `encounter_id` |
| `vitals` | Measurement | `reading_id` when supplied |

Two readings of 25.2500 at 00:01 and 00:02 give one distinct value but two observations. If `sensor.select("device_id", "ts_start").unique()` returns fewer rows than the input, some keys repeat.

*Adapted from DataCooker, Time Series, slide 3.*

### Distinct counts and prefix filters

A clinic wants the share of patients with a recorded diagnosis code starting with `E11`. The denominator includes everyone with a qualifying diagnosis event at that site during the reporting period.

| Site | Patient | Code | Starts with `E11`? |
| --- | --- | --- | --- |
| North | A | E11.9 | Yes |
| North | A | E11.65 | Yes |
| North | B | I10 | No |
| North | C | I10 | No |
| South | B | I10 | No |

North has two matches among four records. How many **patients** qualify? Should South appear in the report?

#### Code Snippet: Count within the eligible population

```python
patient = pl.col("patient_id")
match = pl.col("code").str.starts_with("E11")

by_site = eligible_events.group_by("site_id").agg(
    patient.drop_nulls().n_unique().alias("seen"),
    patient.filter(match).drop_nulls().n_unique().alias("matched"),
)
```

Filtering **inside** the second aggregation preserves North's denominator and South's zero. Divide `matched` by `seen` only when `seen` is positive. Rank sites using the full fraction before rounding for display.

#### Reference Card: Which count would you put in SQL?

| Count | Polars | SQL |
| --- | --- | --- |
| Rows | `pl.len()` | `COUNT(*)` |
| Recorded IDs | `patient.count()` | `COUNT(patient_id)` |
| Identifiable patients | `patient.drop_nulls().n_unique()` | `COUNT(DISTINCT patient_id)` |

Polars counts null as a distinct value in `n_unique()`. Try IDs `[7, 7, null]` with heart rates `[70, 80, 120]`.

- One identifiable patient contributes two readings with a mean of 75.
- All three readings qualify for a measurement average of 90. Report one unidentified reading separately.
- Polars groups missing IDs together. Use `groupby("patient_id", dropna=False)` for the same audit in pandas.

### SQL interview practice

> Return each site’s eligible patient count and the number with an E11 code. Keep sites with eligible patients and zero matches.

Clarify whether B counts once overall or once at each site. Here B contributes to both site denominators.

`FROM` identifies the input. `GROUP BY` makes one result row per site. `SELECT` specifies what to return. A `WHERE` clause would filter rows before grouping.

`LIKE 'E11%'` matches the prefix. Which rows would disappear if you added `WHERE code LIKE 'E11%'`?

<details>
<summary>Compare your reasoning with a SQL answer</summary>

`CASE` returns an ID for matching rows and null otherwise. `COUNT(DISTINCT ...)` ignores nulls and repeated IDs.

```sql
SELECT site_id,
       COUNT(DISTINCT patient_id) AS seen,
       COUNT(DISTINCT CASE WHEN code LIKE 'E11%' THEN patient_id END) AS matched
FROM eligible_events
GROUP BY site_id
ORDER BY site_id
```

| Site | Seen | Matched | Matched ÷ seen |
| --- | ---: | ---: | ---: |
| North | 3 | 1 | 33.3% |
| South | 1 | 0 | 0% |

The last column divides the two SQL counts. With that `WHERE` clause, North would report 100% and South would disappear.

</details>

**Interview question.** West sent no events. How would you include West and distinguish it from South?

Start with the site roster. A left join keeps every site, even without a matching row in `by_site`. South has a share of zero. West has no denominator. Which site needs a call about missing data?

### `group_by` + `agg` + `join`

The distinct patient count looks right after an analyst joins heart rates to encounters. Does the mean survive?

| Patient | Heart rates | Visits | Rows after matching on patient alone |
| --- | --- | ---: | ---: |
| A | 70, 80 | 3 | 6 |
| B | 120 | 1 | 1 |

#### Code Snippet: A join that silently changes the answer

```python
wrong = readings.join(encounters, on="patient_id", how="inner")
wrong.select(pl.len(), patient.n_unique(), pl.mean("heart_rate"))
```

| Calculation | Contributions | Patients | Mean |
| --- | --- | ---: | ---: |
| Each measurement once | 70, 80, 120 | 2 | 90.0 |
| After the faulty join | 70 and 80 three times each, 120 once | 2 | 81.4 |
| Each patient once | 75, 120 | 2 | 97.5 |

A patient visiting two facilities creates another trap. Selecting visits at UCSF can still pull in that patient's ZSFG readings.

| Question | Approach |
| --- | --- |
| Where was each measurement taken? | Group vitals by their own facility. Skip the encounter join. |
| Which visit produced it? | Require a reliable encounter key. Check for missing and multiple matches. |
| Should patients contribute equally? | Average within patient first, then average those results. |

Compare reading IDs before and after matching when available. One duplicated reading can hide one dropped reading.

### Read the plan alongside the question

A lab report groups HbA1c by age group and gender. Read this simplified optimized plan from the scans upwards.

```text
AGGREGATE mean(result_value) BY age_group, gender
  LEFT JOIN ON patient_id
    LEFT   SCAN labs.parquet      SELECTION test_name == "HbA1c"
    RIGHT  SCAN profiles.parquet
```

```python
a1c = labs.filter(pl.col("test_name") == "HbA1c")
report = (
    a1c.join(profiles, on="patient_id", how="left", validate="m:1")
    .group_by("age_group", "gender")
    .agg(pl.mean("result_value").alias("avg_hba1c"))
)
print(report.explain())
```

`validate="m:1"` permits many labs per patient and checks that profile keys are unique. A left join keeps labs without profiles. Check missing matches before interpreting the groups.

Within one group, a patient contributes 6, 6 and 6. Another contributes 10. The mean reading is 7. The mean of patient averages is 8.

### `sort()` and `sample()`

![A librarian sorts every book’s pages together by page number.](media/xkcd_2791.png)

Ana has readings at 08:00 and 08:02. Bo has one at 08:01. How long since Ana's last reading?

Sorting everyone together suggests one minute. Within Ana's records the gap is two minutes. A random sample could lose her first reading entirely.

| Goal | Method |
| --- | --- |
| Inspect the first rows | `query.head(20).collect()` |
| Sample a table that already fits | `df.sample(n=min(2000, df.height), shuffle=True, seed=223)` |
| Recover each patient's sequence | `query.sort("patient_id", "timestamp")` before calculating gaps within patient |

### Build one row per bedtime date

![A fictional clock skips 2027 after a year of negative leap seconds.](media/xkcd_3343.png)

Two readings five minutes apart can land on different dates. The diary labels nights by **bedtime**. For an overnight window from 22:00 through 06:59, which records belong to January 15?

| Local timestamp | Bedtime date | Eligible from January 15? |
| --- | --- | --- |
| January 15, 00:20 | January 14 | No |
| January 15, 23:58 | January 15 | Yes |
| January 16, 00:03 | January 15 | Yes |

```python
ts = pl.col("ts_start")
hour = ts.dt.hour()
bedtime = (
    pl.when(hour <= 6).then(ts.dt.offset_by("-1d").dt.date())
    .otherwise(ts.dt.date())
)
```

Use segments that passed the quality check and have a verified participant ID. Assign bedtime dates **before** applying the diary cutoff.

```python
overnight = segments.filter((hour >= 22) | (hour <= 6))
dated = overnight.with_columns(bedtime.alias("date"))
nightly = dated.group_by("user_id", "date").agg(
    pl.len().alias("num_segments"),
    pl.mean("heart_rate").alias("night_mean_hr"),
)
roster = diary.join(nightly, on=["user_id", "date"], how="left", validate="1:1")
```

The eligible diary dates on the left determine which nights survive. `validate="1:1"` checks key uniqueness on both sides. Use `pl.col("num_segments").fill_null(0)` for absent segments. Leave the mean heart rate missing.

Compare `pl.len()` with `pl.struct("user_id", "date").n_unique()`. Both should equal the number of eligible diary nights.

## LIVE DEMO!!

[Investigate the discrepancy in night coverage in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/02/demo/02a_lazy_join.ipynb)

## Building a Polars Pipeline

### Pipeline anatomy

Our colleague needs a report by measurement site. What would joining encounters buy us?

![Raw measurements pass through validation into a monthly report. The detailed extract branches off before aggregation.](media/measurement_flow.svg)

*Adapted from the course collection's DE flow diagram and the [raw, validated and reporting layers](https://learn.microsoft.com/en-us/azure/databricks/lakehouse/medallion) used in data engineering.*

The facility is already in `vitals`. Skip the join. When matching is necessary, check the expected rows before aggregating.

### A configured report

Let the analyst change sites and dates without editing Python.

```yaml
path: "data/vitals/*.parquet"
facilities: ["UCSF", "ZSFG"]
start: "2024-01-01"
end: "2025-01-01"
output: "monthly.parquet"
```

Read the YAML with `yaml.safe_load`. These timestamps use local reporting time.

```python
from datetime import datetime

start = datetime.fromisoformat(config["start"])
end = datetime.fromisoformat(config["end"])
if start >= end:
    raise ValueError("The reporting period must end after it starts")

in_scope = pl.scan_parquet(config["path"]).filter(
    pl.col("facility").is_in(config["facilities"]),
    pl.col("timestamp").is_between(start, end, closed="left"),
)
```

`closed="left"` includes the start and excludes the end. Adjacent years can share a boundary without counting midnight twice.

| Reading | In the 2024 report? |
| --- | --- |
| December 31, 2023 at 23:59 | No |
| January 1, 2024 at 00:00 | Yes |
| December 31, 2024 at 23:59 | Yes |
| January 1, 2025 at 00:00 | No |

Move the end forward one day. Would 24 rows still be the upper limit?

### Monthly facility summary

Truncate timestamps to the first day of each month. The resulting key retains the year and sorts chronologically.

```python
month = pl.col("timestamp").dt.truncate("1mo").alias("month")
monthly = (
    in_scope.group_by("facility", month)
    .agg(pl.len().alias("num_vitals"), pl.mean("heart_rate").alias("avg_hr"))
    .sort("facility", "month")
)
result = monthly.collect(engine="streaming")
```

Four rows from the summary of one million synthetic readings appear below.

| Facility | Month | Readings | Mean heart rate |
| --- | --- | ---: | ---: |
| UCSF | January 2024 | 9,402 | 87.12 |
| UCSF | February 2024 | 8,828 | 86.71 |
| ZSFG | January 2024 | 9,454 | 86.81 |
| ZSFG | February 2024 | 8,889 | 87.11 |

If a heart rate is missing, `pl.len()` still counts the row. Add `pl.col("heart_rate").count()` to show how many values contributed to the mean.

### `to_pandas()` for plotting

![Monthly mean heart rates in the two synthetic facilities. UCSF falls from January to February while ZSFG rises.](media/monthly_hr.svg)

Convert the 24 rows when a plotting workflow expects pandas. Use one line per site.

```python
import altair as alt

alt.Chart(result.to_pandas()).mark_line(point=True).encode(
    x="month:T", y=alt.Y("avg_hr:Q", scale=alt.Scale(zero=False)),
    color="facility:N", strokeDash="facility:N"
)
```

### pandas vs Polars

Why does this scan need only **three** columns? Compare keys, counts and means before comparing timings.

| Engine | Query time | Peak process memory | Estimated result size |
| --- | ---: | ---: | ---: |
| pandas 3.0.5 with PyArrow 25 | 59 ms | 219 MiB | 867 bytes |
| Polars 2.2.0 streaming | 22 ms | 133 MiB | 576 bytes |

Both found **221,341 readings** across the same 24 groups. Both results fit in a kilobyte.

<details>
<summary>What exactly did the benchmark measure?</summary>

Python 3.13 on four ARM cores. Each number is the median of three fresh processes with cached input in RAM. Query time excludes imports. Peak resident memory includes them. Each library estimates its own table size differently.

Both read facility, timestamp and heart rate from the same Parquet file. pandas used `read_parquet(columns=..., filters=...)` and grouped by facility and `pd.Grouper(key="timestamp", freq="MS")`. Both sorted the result.

</details>

### Memory profile and streaming limits

![A possible streaming run levels off below the RAM limit while the eager run exceeds it.](media/memory_plateau.svg)

A simple filter can finish one batch and release its memory. What if each incoming batch adds another million distinct patients to a running summary?

![An illustrative resource monitor shows RAM rising from 6 to 13 GB even as CPU use falls.](media/resource_monitor.png)

Watch the process in `htop` or Activity Monitor. The second run never levels off. What is it retaining?

| Operation | What might grow? | First thing to try |
| --- | --- | --- |
| Grouping | One running calculation per key | Check the number of groups |
| Join | Every combination of repeated keys | Validate the relationship |
| Global sort | Data needed to establish order | Sort the small summary |
| Wide pivot | One column per distinct label | Keep the table long |

A preview limits the rows returned. A global sort before `head(20)` can still require work across the entire input.

![At datacenter scale the technicians debate whether replacing the entire building is economical.](media/xkcd_datacenter.png)

### Release a configured report

Two nights have readings `[70, 70]` and `[50, 90]`. Both average 70. Could the monthly summary answer a question about peaks?

*Adapted from DataCooker, Time Series, slides 31 and 32.*

Keep the extract for questions about individual observations. Compare the two saved outputs for the same sites and dates. Offer a CSV of the small summary for spreadsheet users.

```python
result.write_parquet(config["output"])
published = pl.read_parquet(config["output"])
detail_count = saved.select(pl.len()).collect().item()
if published["num_vitals"].sum() != detail_count:
    raise ValueError("Monthly counts disagree with the saved extract")
```

#### Reference Card: Before releasing the report

| Check | Evidence |
| --- | --- |
| Same inputs | Record the file version, sites and date boundaries |
| Same population | Compare the saved extract count with the summed monthly counts |
| Complete reporting period | Check all expected facility and month pairs for omissions and duplicates |
| Same calculations | Compare selected groups with their source readings |
| Reproducible run | Log settings, row counts, elapsed time and output paths |

From `02/demo`, the wearable report takes one configuration file.

```bash
uv run python 03a_batch_report.py --config 03a_config.yaml
```

Which nights count toward sensor coverage? Which have both measurements needed for a correlation?

## LIVE DEMO!!!

[Audit the configured report in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/02/demo/03a_batch_report.ipynb) · [Local command and setup](BONUS.md)
