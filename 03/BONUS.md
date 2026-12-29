# Week 03 bonus: SQL administration and dialect details

The core lecture stops after a read-only CTE and window query. Use this file after the assignment for production-oriented patterns.

## Safe data modification

Use a scratch database for `INSERT`, `UPDATE`, and `DELETE`. Preview the exact rows with `SELECT`, include a narrow `WHERE`, and validate counts after the write. Use the examples below on a scratch copy.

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

Always run the matching `SELECT`, count affected rows, and use a transaction when the engine supports rollback.

## Dates, views, and performance

`CAST`, `date_part`, `DATE_TRUNC`, views, materialized views, and `EXPLAIN` become useful when a query is reused or a table grows. Check the engine's dialect before moving a DuckDB query to SQLite or PostgreSQL.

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

Use SQL to reduce a cohort, then use pandas for plots or modeling. SQLite uses Python's standard library; DuckDB can return a DataFrame directly.

```python
import sqlite3
import pandas as pd

conn = sqlite3.connect("clinic.db")
report = pd.read_sql_query(
    "SELECT department, COUNT(*) AS visits FROM encounters GROUP BY department",
    conn,
)
```

## Advanced patterns

`NULLIF` prevents divide-by-zero errors. `NULLS FIRST`, `NULLS LAST`, `LIMIT`, `OFFSET`, `INSERT ... SELECT`, and `UPDATE ... FROM` are useful extensions after students can explain the row grain of the result.

```sql
SELECT numerator / NULLIF(denominator, 0) AS rate
FROM metrics;

SELECT patient_id, lab_value
FROM labs
ORDER BY lab_value NULLS LAST
LIMIT 50 OFFSET 100;
```

## Read files with DuckDB

The core notebooks use SQLite and a frozen database. DuckDB also queries files directly. Use `read_csv_auto` to inspect inferred types or `read_parquet` to inspect a file with stored types. Verify the parsed column definitions and row count before treating the import as authoritative.

```sql
SELECT * FROM read_csv_auto('tracks_sample.csv') LIMIT 5;
SELECT COUNT(*) FROM read_parquet('tracks_sample.parquet');
```

Read the supplied SQLite database directly with Python's `sqlite3`, or use a matching SQLAlchemy driver to connect JupySQL. Dialect-specific attachment and import commands belong to the engine you actually connect to.
