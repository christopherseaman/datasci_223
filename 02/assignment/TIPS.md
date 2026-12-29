# Assignment 02 Tips

## Lazy scans

- Use `pl.scan_parquet(config["data"]["events_path"])` for events.
- Call `.collect_schema()` to verify columns without loading data.

## Polars patterns

- Convert `event_ts` to `Datetime` once in a `.with_columns(...)` call.
- For distinct patients per site, use `.select([...]).unique().group_by(...).agg(pl.len())`.
- Use the configured prefix with `.str.starts_with(prefix)` for the numerator.

Example pattern:

```python
# Verify parsing + filter logic before any joins/aggregations
events_filtered = events.with_columns(
    pl.col("event_ts").str.strptime(pl.Datetime, strict=False)
).filter(pl.col("event_ts") >= start_date)

dx_events = events_filtered.filter(pl.col("record_type") == "ICD-10-CM")
print(events_filtered.collect_schema())
print(dx_events.collect_schema())
```

Count distinct `site_id, patient_id` pairs in `dx_events` for the denominator.

## Diabetes filter

```python
prefix = config["data"]["diabetes_prefix"]
dx_diabetes = dx_events.filter(pl.col("code").str.starts_with(prefix))
```

## Evidence before release

- Count diagnostic rows before deduplicating patients. Use `pl.len()` within site groups for the row count.
- Keep a site in the evidence whenever it has an eligible diagnosis record. Apply the configured minimum when producing the final report.
- You can compute both counts in one group-by with filtered expressions, or aggregate the matching rows separately and left join the counts.

## Join flow

- Begin from the denominator table. Left join the numerator by `site_id` and fill missing counts with zero.
- Join `sites` to add `site_name` and `site_type`. Count a patient who has qualifying rows at multiple sites once at each site.

## Streaming tips

- `.collect(engine="streaming")` works well after filtering and grouping.
- Avoid `.sort()` until after aggregation to keep streaming efficient.

## Output writing

Use the configured paths and create each file's parent directory before writing.

```python
from pathlib import Path

for filename in config["outputs"].values():
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
```

## Debugging

- Print `LazyFrame.explain()` if filters seem ignored.
- If outputs are empty, check your date filter and prefix filter first.
