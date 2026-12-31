# Week 03 bonus: SQL administration and dialect details

The same query can produce different results in SQLite and DuckDB. Check date types, division and sort order when moving between engines.

## Safe data modification

Use a scratch copy for these independent examples. Preview the exact rows with `SELECT`, include a narrow `WHERE` and check counts before committing.

```sql
INSERT INTO review_queue (patient_id, reason)
SELECT patient_id, 'high cost'
FROM encounters
WHERE total_cost >= 1000;

UPDATE encounters
SET department = 'Cardiology'
WHERE department_id = 4;

DELETE FROM encounters
WHERE encounter_date < '2010-01-01';
```

The insert adds one queue entry per qualifying visit. Two expensive visits by the same patient create two entries. Use `SELECT DISTINCT patient_id, 'high cost'` for one entry per patient within this batch.

## Dates, views, and performance

DuckDB's `DATE_TRUNC` keeps January 2024 separate from January 2025. Grouping by `date_part('month', encounter_date)` combines both under 1. In SQLite, use `strftime('%Y-%m', encounter_date)` for ISO dates.

```sql
SELECT DATE_TRUNC('month', encounter_date) AS month, COUNT(*) AS visits
FROM encounters
GROUP BY month
ORDER BY month;

CREATE VIEW high_cost_encounters AS
SELECT encounter_id, patient_id, total_cost
FROM encounters
WHERE total_cost >= 1000;

EXPLAIN SELECT department, COUNT(*)
FROM encounters
GROUP BY department;
```

Filter early, select only needed columns, and inspect the plan before adding indexes.

## SQL and Python handoff

Use SQL to reduce a cohort, then use pandas for plots or modeling. This SQLite query returns one row per department, including a separate group for missing department names if present.

```python
import sqlite3
import pandas as pd
from contextlib import closing

query = "SELECT department, COUNT(*) AS visits FROM encounters GROUP BY department"
with closing(sqlite3.connect("clinic.sqlite")) as conn:
    report = pd.read_sql_query(query, conn)
```

## Advanced patterns

`NULLIF` converts a zero denominator to `NULL`. Multiplying by `1.0` gives 0.75 for 3 out of 4 even in SQLite, where integer division would return 0.

```sql
SELECT 1.0 * numerator / NULLIF(denominator, 0) AS rate
FROM metrics;

SELECT lab_id, patient_id, value
FROM labs
ORDER BY value NULLS LAST, lab_id
LIMIT 50 OFFSET 100;
```

The second query skips the first 100 results. A unique `lab_id` breaks ties, keeping records on the same page across repeated queries on unchanged data.

## Read files with DuckDB

The demos use a fixed SQLite database. DuckDB can read the track samples in `03/demo/` directly. CSV types are inferred and Parquet types are stored in the file.

```sql
SELECT * FROM read_csv_auto('tracks_sample.csv') LIMIT 5;
SELECT COUNT(*) FROM read_parquet('tracks_sample.parquet');
```

The CSV preview shows five rows. Both files contain 50 distinct tracks. Matching counts alone would miss a changed price or a different set of track IDs.
