# 03: Join the DISTINCT with SQL

## Links & Self-Guided Review

- [Analytics Technical Interview](https://app.notion.com/p/sqrlly/Analytics-Technical-Interview-9db281f9f10e49f298f6c6730b1a5cb2) · [Worked answers in DuckDB](https://christopherseaman.github.io/datasci_223/03/interview/)
- [Fivetran interview take-home](https://github.com/christopherseaman/five_twelve) · lead scoring project
- [BONUS: SQL administration and dialect details](BONUS.md)

<details>
<summary>SQL documentation and style guide</summary>

- [DuckDB docs](https://duckdb.org/docs/) · embedded analytics database with strong CSV support
- [JupySQL](https://github.com/ploomber/jupysql) · SQL magics for notebooks
- [SQL Style Guide](https://www.sqlstyle.guide/) · readable query conventions
- [SQLite docs](https://www.sqlite.org/docs.html) · lightweight SQL reference
- [PostgreSQL docs](https://www.postgresql.org/docs/) · production SQL dialect used widely in health systems

</details>

## Outline

| Topic | SQL methods | Demo |
| --- | --- | --- |
| Reading tables | Notebook connections, missing values, filters and counts | Measure invoice revenue |
| Combining tables | Imports, grouped summaries, joins and logical query order | Reconcile line totals with invoices |
| Comparing rows | Subqueries, named queries, windows, dates, views and Python | Rank genres within markets |
| Reference | Data modification, performance and advanced SQL patterns | |

## Why SQL still runs the data world

Structured Query Language (SQL) works with tables. Each encounter row represents one visit. Patients can have many visits.

| Application | SQL tasks |
| --- | --- |
| EHR reporting | Cohorts, encounters, lab results |
| Claims data | Cost summaries, utilization, billing audits |
| Research datasets | Cleaning, joining, aggregating |
| Analytics stacks | ELT pipelines (extract → load → transform), dashboards, scheduled reports |

![XKCD: Data Point](media/xkcd_data_point.png)

#### Reference Card: Why SQL matters

| Strength | Practical benefit |
| --- | --- |
| Declarative | Specify results. The database plans execution. |
| Scalable | Summarize millions of visits before loading into Python. |
| Transferable | Similar syntax across DuckDB, SQLite, PostgreSQL |
| Composable | Combine and reuse queries |

#### Code Snippet: Smallest useful query

```sql
SELECT patient_id, age, sex
FROM demographics
LIMIT 5;
```

Without `ORDER BY`, `LIMIT 5` can return any five rows.

## SQL in notebooks (JupySQL + DuckDB/SQLite)

The demos use Python’s `sqlite3` through `query(sql)`, which returns a pandas DataFrame. JupySQL provides notebook commands called **magics** for querying SQLite and DuckDB.

### JupySQL magics

In a new uv project, run `uv add duckdb duckdb-engine jupysql pandas==3.0.5` and select the project kernel.

#### Reference Card: JupySQL magics

| Magic | Scope |
| --- | --- |
| `%sql` | One line |
| `%%sql` | Whole cell, starting on line one |

#### Code Snippet: Count lab records after connecting

```python
%sql SELECT COUNT(*) FROM labs
```

`COUNT(*)` includes lab records with missing results.

### DuckDB and SQLite connections

SQLAlchemy connects JupySQL to both engines. Each uses its own file format. A path typo can create a perfectly good empty database.

#### Reference Card: Local connections

| Engine | Connection string | Notes |
| --- | --- | --- |
| DuckDB | `duckdb:///clinic.duckdb` | CSV and Parquet analytics |
| SQLite | `sqlite:///clinic.sqlite` | Portable file-based database |

#### Code Snippet: Connect to DuckDB

```python
%load_ext sql
%sql duckdb:///clinic.duckdb
```

SQLite lists tables with `SELECT name FROM sqlite_master WHERE type = 'table'`. `PRAGMA table_info(invoices)` lists columns. Positive `pk` values mark positions in the primary key identifying each row.

### DuckDB + SQLite attachments

#### Reference Card: DuckDB SQLite attach

| Statement | Effect |
| --- | --- |
| `INSTALL`, `LOAD` | Fetch and activate SQLite extension |
| `ATTACH` | Open SQLite file for reading |
| `SHOW TABLES` | List attached tables |

#### Code Snippet: Attach SQLite in DuckDB

```sql
INSTALL sqlite;
LOAD sqlite;
ATTACH 'chinook.sqlite' AS chinook (TYPE SQLITE, READ_ONLY);
SHOW TABLES FROM chinook;
```

The `chinook` prefix locates `invoices` and `invoice_items` in the attached database.

### SQL results in pandas

![SQL and pandas both count five rows but find only four distinct names.](media/sql_to_pandas.png)

Both Alice rows contribute to the 355,000 total. `DISTINCT Name` returns Alice once.

#### Reference Card: Notebook setup

| Step | Command |
| --- | --- |
| Load magic | `%load_ext sql` |
| Connect | `%sql` followed by the connection string |
| Capture line | `result = %sql SELECT * FROM labs LIMIT 5` |
| Capture cell | `%%sql result <<` |
| Return DataFrame | `result.DataFrame()` |

#### Code Snippet: Preview from the connected database

```python
%%sql
SELECT * FROM demographics
LIMIT 5;
```

`SELECT *` returns every column for the five preview rows.

#### Code Snippet: Capture one line

```python
result = %sql SELECT * FROM demographics LIMIT 5
preview = result.DataFrame()
```

`.DataFrame()` converts the captured JupySQL result to pandas.

#### Code Snippet: Capture a whole cell

```python
%%sql invoice_counts <<
SELECT BillingCountry, COUNT(*) AS invoice_count
FROM chinook.invoices
GROUP BY BillingCountry
ORDER BY invoice_count DESC, BillingCountry
```

`DESC` lists country totals from most invoices to fewest.

### Querying DataFrames with SQL

DuckDB’s **replacement scan** finds DataFrames by name when no table matches. JupySQL needs `python_scan_all_frames` to reach notebook variables.

#### Reference Card: DataFrame queries

| Pattern | Usage |
| --- | --- |
| Search the calling frames | `%sql SET python_scan_all_frames=true` |
| Query DataFrame | `%sql SELECT * FROM df WHERE age >= 35` |
| Capture result | `result = %sql SELECT * FROM df` |

#### Code Snippet: Query a DataFrame

```python
import pandas as pd

%sql SET python_scan_all_frames=true

df = pd.DataFrame({
    'patient_id': [1, 2, 3, 4, 5],
    'age': [25, 30, 35, 40, 45],
    'encounter_date': ['2023-12-31', '2024-01-01', '2024-01-02', '2024-01-03', '2024-01-04'],
    'department': ['Cardio', 'Neuro', 'Cardio', 'Neuro', 'Cardio']
})

%sql SELECT department, COUNT(*) AS count FROM df GROUP BY department
```

Across all dates, Cardio has three encounters and Neuro two.

## SQL basics

`WHERE` keeps only true matches, excluding false and unknown results.

### Comments, semicolons, and NULLs

Semicolons separate statements. `--` starts a line comment. Even `NULL = NULL` evaluates to unknown.

| Value | Interpretation | Correct check |
| --- | --- | --- |
| `NULL` | Missing value | `IS NULL` / `IS NOT NULL` |
| Empty string | Present but blank | `= ''` |
| Zero | Numeric value | `= 0` |

#### Reference Card: NULL handling

| Goal | Expression |
| --- | --- |
| Missing results | `WHERE value IS NULL` |
| Label missing names | `COALESCE(test_name, 'unknown')` |
| Results including zero | `WHERE value IS NOT NULL` |

#### Code Snippet: NULL safe filtering

```sql
SELECT patient_id, test_name, value
FROM labs
WHERE value IS NOT NULL
ORDER BY test_name;
```

Of three A1C records, `IS NOT NULL` keeps A’s 8 and 9 and excludes B’s missing result.

### COALESCE

Replacing B’s missing value with zero lowers the mean from 8.5 to 5.67.

#### Reference Card: COALESCE

| Function | Purpose | Example |
| --- | --- | --- |
| `COALESCE` | First nonmissing argument | `COALESCE(test_name, 'unknown')` |

#### Code Snippet: Label missing results for display

```sql
SELECT patient_id, value, COALESCE(CAST(value AS VARCHAR), 'missing') AS display_value
FROM labs;
```

`CAST` converts numbers to text for display while `value` stays numeric.

### SELECT, WHERE, ORDER BY, LIMIT, DISTINCT

| encounter_id | patient_id | encounter_date | department | total_cost |
| --- | --- | --- | --- | --- |
| 103 | 2009 | 2024-03-06 | Cardiology | 560.00 |
| 102 | 2006 | 2024-03-01 | Emergency | 980.00 |
| 101 | 2010 | 2024-02-28 | Emergency | 1500.00 |

#### Reference Card: Core clauses

| Clause | Purpose | Example |
| --- | --- | --- |
| `SELECT` | Choose columns | `SELECT patient_id, age` |
| `WHERE` | Filter rows | `WHERE age >= 18` |
| `ORDER BY` | Sort results | `ORDER BY total_cost DESC` |
| `LIMIT` | Return at most N rows | `LIMIT 10` |
| `DISTINCT` | Unique selected rows | `SELECT DISTINCT department` |

#### Reference Card: WHERE operators

| Operator | Purpose | Example |
| --- | --- | --- |
| Comparisons | Match values | `age >= 18` |
| Logical | Combine conditions | `age >= 18 AND sex = 'F'` |
| `IN` | Match a set | `department IN ('ER', 'ICU')` |
| `BETWEEN` | Include both endpoints | `total_cost BETWEEN 100 AND 500` |
| `LIKE` | Pattern match | `test_name LIKE '%A1C%'` |

![XKCD Planet Database. A search for a habitable planet returns Earth.](../02/media/xkcd_3311.png)

`AND star <> 'Sol'` excludes Earth because `<>` means “not equal”.

#### Code Snippet: Basic filtering

```sql
SELECT encounter_id, patient_id, department, total_cost
FROM encounters
WHERE total_cost >= 500
ORDER BY total_cost DESC, encounter_id
LIMIT 5;
```

All three visits qualify. Patient 2010 leads at 1,500. `encounter_id` breaks cost ties.

### CASE WHEN

#### Reference Card: CASE WHEN

| Pattern | Purpose | Example |
| --- | --- | --- |
| `CASE WHEN ... THEN ... END` | First true condition | `CASE WHEN age >= 65 THEN 'senior' END` |

#### Code Snippet: Conditional labels

```sql
SELECT patient_id,
    CASE
        WHEN age IS NULL THEN 'unknown'
        WHEN age >= 65 THEN 'senior'
        WHEN age >= 18 THEN 'adult'
        ELSE 'minor'
    END AS age_group
FROM demographics;
```

At 65, both comparisons pass. The first match wins, giving `'senior'`. Check for missing ages before assigning `'minor'`.

### COUNT(DISTINCT ...)

#### Reference Card: COUNT DISTINCT

| Expression | For `(A, 8)`, `(A, 9)` and `(B, NULL)` |
| --- | --- |
| `COUNT(*)` | 3 rows, including nulls |
| `COUNT(value)` | 2 nonmissing measurements, both for A |
| `COUNT(DISTINCT patient_id)` | 2 unique nonmissing IDs, A and B |

#### Code Snippet: Unique patients per department

```sql
SELECT department, COUNT(DISTINCT patient_id) AS unique_patients
FROM encounters
GROUP BY department;
```

Each department counts a returning patient only once.

### DISTINCT vs GROUP BY

#### Reference Card: DISTINCT vs GROUP BY

| Tool | Best for | Example |
| --- | --- | --- |
| `DISTINCT` | Unique rows | `SELECT DISTINCT department FROM encounters` |
| `GROUP BY` | Aggregation | `SELECT department, COUNT(*) FROM encounters GROUP BY department` |

#### Code Snippet: Unique departments

```sql
SELECT DISTINCT department
FROM encounters
ORDER BY department;
```

The three visits yield two departments, Cardiology and Emergency. Without `GROUP BY`, `ROUND(SUM(total_cost), 2)` totals all three visits at 3,040.00.

### IN vs EXISTS

#### Reference Card: IN vs EXISTS

| Tool | Best for | Example |
| --- | --- | --- |
| `IN` | Membership in a list or query result | `WHERE id IN (SELECT ...)` |
| `EXISTS` | Any rows from a nested query | `WHERE EXISTS (SELECT 1 ...)` |

#### Code Snippet: EXISTS pattern

```sql
SELECT d.patient_id, d.age
FROM demographics AS d
WHERE EXISTS (
    SELECT 1
    FROM labs AS l
    WHERE l.patient_id = d.patient_id
);
```

`d` and `l` are table aliases. The **correlated subquery** reads `d.patient_id` from the outer query. Both labs match, but `EXISTS` selects A only once.

### LIKE vs ILIKE

`_` matches one character. `%` matches zero or more characters. `'Swe%'` matches Sweden.

#### Reference Card: LIKE vs ILIKE

| Tool | Purpose | Example |
| --- | --- | --- |
| `LIKE` | Case sensitive in DuckDB, ignores ASCII case by default in SQLite | `test_name LIKE '%A1C%'` |
| `ILIKE` | Ignore case in DuckDB or PostgreSQL | `test_name ILIKE '%a1c%'` |

#### Code Snippet: Pattern matching

```sql
SELECT patient_id, test_name
FROM labs
WHERE LOWER(test_name) LIKE '%a1c%';
```

SQLite lacks `ILIKE`. `LOWER` matches both `HbA1c` and `A1C` across engines.

## LIVE DEMO!

[Find the invoice total in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/03/demo/01a_setup_chinook.ipynb)

## Importing data and defining tables

DuckDB queries files directly or saves them as tables.

![Check identifiers and dates before saving a reusable DuckDB table.](media/duckdb_import.svg)

### DuckDB `read_csv_auto`

`read_csv_auto` infers column types from a sample of rows.

#### Reference Card: `read_csv_auto` (DuckDB)

| Feature | Benefit | Example |
| --- | --- | --- |
| Auto schema | Fast exploration | `SELECT * FROM read_csv_auto('file.csv')` |

#### Code Snippet: Quick CSV scan

```sql
SELECT * FROM read_csv_auto('demographics.csv') LIMIT 5;
```

Integers lose leading zeros. `types = {'patient_id': 'VARCHAR'}` preserves `'00123'`.

### DuckDB `read_parquet`

Parquet stores column types. DuckDB reads only the two selected columns.

#### Reference Card: `read_parquet` (DuckDB)

| Feature | Benefit | Example |
| --- | --- | --- |
| Columnar reads | Faster analytics | `SELECT * FROM read_parquet('file.parquet')` |

#### Code Snippet: Parquet scan

```sql
SELECT patient_id, encounter_date FROM read_parquet('encounters.parquet');
```

### COPY for bulk load

`COPY` appends rows by position. Check column order before loading.

#### Reference Card: COPY

| Option | Purpose | Example |
| --- | --- | --- |
| `HEADER` | Skip header row | `HEADER true` |
| `DELIMITER` | Customize separator | `DELIMITER ','` |

#### Code Snippet: COPY from CSV

```sql
COPY demographics
FROM 'demographics.csv'
(FORMAT CSV, HEADER true);
```

Repeated imports duplicate rows unless a constraint prevents them.

### COPY for exports

#### Reference Card: COPY TO

| Format | Example | Notes |
| --- | --- | --- |
| CSV | `COPY (...) TO 'file.csv' (HEADER)` | Easy to inspect |
| Parquet | `COPY (...) TO 'file.parquet' (FORMAT PARQUET)` | Efficient analytics |

#### Code Snippet: Export to CSV and Parquet

```sql
COPY (SELECT * FROM demographics ORDER BY patient_id LIMIT 100)
TO 'demographics_sample.csv' (HEADER, DELIMITER ',');

COPY (SELECT * FROM demographics ORDER BY patient_id LIMIT 100)
TO 'demographics_sample.parquet' (FORMAT PARQUET);
```

Sorting by unique patient ID aligns the two samples.

### CREATE TABLE and COPY

#### Reference Card: CREATE TABLE and COPY

| Command | Effect |
| --- | --- |
| `CREATE TABLE` | Define columns and types |
| `COPY` | Load into existing columns |

#### Code Snippet: Create table + load

```sql
CREATE TABLE demographics (
    patient_id VARCHAR,
    age INTEGER,
    sex TEXT
);
COPY demographics FROM 'demographics.csv' (FORMAT CSV, HEADER true);
```

`VARCHAR` preserves `00123`. `INTEGER` rejects an age of `'unknown'`.

#### Reference Card: Common import patterns

| Pattern | Use case |
| --- | --- |
| `read_csv_auto` | Infer CSV types |
| `read_parquet` | Read selected columns |
| `CREATE TABLE AS` | Save query results |
| `COPY` | Load existing table |

#### Code Snippet: Create table from CSV

```sql
CREATE TABLE demographics AS
SELECT * FROM read_csv_auto('demographics.csv');
```

`CREATE TABLE AS` adopts the query’s inferred types.

## Filtering and aggregation

Grouping changes the **grain** from one row per visit to one per department.

### WHERE vs HAVING

#### Reference Card: WHERE vs HAVING

| Clause | Applies to | Example |
| --- | --- | --- |
| `WHERE` | Rows before grouping | `WHERE encounter_date >= '2024-01-01'` |
| `HAVING` | Groups after `GROUP BY` | `HAVING COUNT(*) >= 6` |

### GROUP BY and aggregates

`COUNT(*)` includes every visit. `AVG(total_cost)` averages only recorded costs.

#### Reference Card: Aggregates

| Function | Purpose | Example |
| --- | --- | --- |
| `COUNT` | Row counts | `COUNT(*)` |
| `AVG` | Mean | `AVG(total_cost)` |
| `SUM` | Totals | `SUM(total_cost)` |
| `MAX` | Largest recorded value | `MAX(total_cost)` |

![WHERE keeps 24 visits. GROUP BY creates three departments. HAVING keeps two with at least six visits.](media/filter_groups.svg)

| Department | Visits before `HAVING` | Avg cost |
| --- | --- | --- |
| Cardiology | 7 | 812.50 |
| Oncology | 5 | 1230.20 |
| Primary Care | 12 | 210.30 |

#### Reference Card: Filtering + aggregates

| Tool | Example | Purpose |
| --- | --- | --- |
| `GROUP BY` | `GROUP BY department` | Define groups |
| `HAVING` | `HAVING COUNT(*) >= 6` | Filter groups |
| Aggregates | `COUNT`, `AVG`, `SUM` | Summarize |

#### Code Snippet: Filter then group

```sql
SELECT department,
    COUNT(*) AS visit_count,
    AVG(total_cost) AS avg_cost
FROM encounters
WHERE encounter_date >= '2024-01-01'
GROUP BY department
HAVING COUNT(*) >= 6
ORDER BY avg_cost DESC;
```

SQL returns two summaries, Cardiology then Primary Care. Pandas `GroupBy.filter` keeps 19 visits under the same rule.

Oncology has five visits and the highest average cost. Excluding it risks [selection bias](media/xkcd_selection_bias.png) in hospital estimates.

### ROUND

Round after aggregation to avoid distorting the mean.

#### Reference Card: ROUND

| Function | Purpose | Example |
| --- | --- | --- |
| `ROUND` | Set decimal places | `ROUND(AVG(total_cost), 2)` |

#### Code Snippet: Rounded averages

```sql
SELECT department, ROUND(AVG(total_cost), 2) AS avg_cost
FROM encounters
GROUP BY department;
```

An average of 812.496 rounds to 812.50, sometimes displayed as 812.5.

## Joins: combine tables safely

Joining one patient’s two visits to three labs by patient ID produces six rows. Each visit matches three labs, tripling summed costs.

### Joins

Each encounter should match at most one demographics row.

#### Reference Card: Join checks

| Check | Test |
| --- | --- |
| Missing or repeated IDs | Compare row, ID and distinct ID counts |
| Extra matches | Compare row counts before and after joining |
| Inflated totals | Count each visit’s cost once |

#### Code Snippet: Pre-join key check

```sql
SELECT COUNT(*) AS visits, COUNT(patient_id) AS known_ids,
       COUNT(DISTINCT patient_id) AS patients
FROM encounters;
```

`A, A, B, NULL` gives 4 visits, 3 with recorded IDs and 2 identifiable patients.

### Join types

Shading shows which keys survive each type of join.

![Join types](media/join_types.png)

#### Reference Card: Join types

| Join | Rows retained | Typical use |
| --- | --- | --- |
| `INNER JOIN` | Matching pairs | Visits with labs |
| `LEFT JOIN` | All left rows and their matches | Keep every patient |
| `RIGHT JOIN` | All right rows and their matches | Keep the right roster |
| `FULL JOIN` | Matches and unmatched rows from either table | Reconcile two rosters |

For `[7, NULL]` on both sides, SQL equality matches only 7. Pandas also matches missing IDs.

#### Code Snippet: Encounter + demographics

```sql
SELECT e.encounter_id, e.department, d.age, d.sex
FROM encounters AS e
LEFT JOIN demographics AS d
    ON e.patient_id = d.patient_id;
```

Unmatched encounters have null demographics. Test `d.patient_id IS NULL` because matched patients can have missing ages.

### ON vs USING

`LEFT JOIN` preserves left rows even when the `ON` condition fails.

#### Reference Card: ON vs USING

| Syntax | Best for | Example |
| --- | --- | --- |
| `ON` | Different names or extra conditions | `ON e.patient_id = d.patient_id` |
| `USING` | Same name | `USING (patient_id)` |

#### Code Snippet: USING clause

```sql
SELECT *
FROM encounters
INNER JOIN demographics
USING (patient_id);
```

![SELECT * with ON returns both patient IDs. USING returns a single shared ID.](media/join_keys.svg)

#### Code Snippet: Count A1C records and measurements separately

| Patient history | `COUNT(*)` | `COUNT(l.patient_id)` | `COUNT(l.value)` |
| --- | ---: | ---: | ---: |
| A, two measured results | 2 | 2 | 2 |
| B, one test without a result | 1 | 1 | 0 |
| C, another test only | 1 | 0 | 0 |

```sql
SELECT d.patient_id, COUNT(*), COUNT(l.patient_id), COUNT(l.value)
FROM demographics AS d
LEFT JOIN labs AS l
    ON l.patient_id = d.patient_id AND l.test_name = 'A1C'
GROUP BY d.patient_id;
```

Filtering in `ON` keeps C with zero A1C tests. Filtering in `WHERE` drops C because the only test has a different name.

### UNION ALL

#### Reference Card: UNION ALL

| Operator | Purpose | Example |
| --- | --- | --- |
| `UNION ALL` | Stack by position, keep duplicates | `SELECT ... UNION ALL SELECT ...` |
| `UNION` | Remove identical rows | `SELECT ... UNION SELECT ...` |

#### Code Snippet: Stack row counts

```sql
SELECT 'encounters' AS table_name, COUNT(*) AS rows FROM encounters
UNION ALL
SELECT 'labs', COUNT(*) FROM labs
ORDER BY table_name;
```

Each table contributes one row labeled with its name.

## SQL statement structure and execution order

### Statement structure

#### Reference Card: Readable structure

| Step | Purpose | Example |
| --- | --- | --- |
| `SELECT` | Choose columns | `SELECT patient_id, age` |
| `FROM` | Pick table | `FROM demographics` |
| `WHERE` | Filter rows | `WHERE age >= 18` |

#### Code Snippet: Skeleton query

```sql
SELECT patient_id, age
FROM demographics
WHERE age >= 18;
```

`WHERE` excludes missing ages because `NULL >= 18` evaluates to unknown.

### Execution order

**Logical order** determines each clause’s input. The database may execute an equivalent plan in a different order.

![SQL execution order](media/reading_sql.png)

#### Reference Card: Execution order (simplified)

| Order | Clause | Visits by department and cost |
| --- | --- | --- |
| 1 | `FROM` + optional `JOIN` | A has 400, 550, 600, 700. B has 900, 1,000. |
| 2 | `WHERE` | Five visits cost over 500 |
| 3 | `GROUP BY` | A has three visits, B has two |
| 4 | `HAVING` | Only A reaches three |
| 5 | `SELECT` | A, 3 |
| 6 | `ORDER BY` | Sort by count |
| 7 | `LIMIT` | One row remains |

#### Code Snippet: Readable query template

```sql
SELECT department, COUNT(*) AS visit_count
FROM encounters
WHERE total_cost > 500
GROUP BY department
HAVING COUNT(*) >= 3
ORDER BY visit_count DESC, department
LIMIT 5;
```

`ORDER BY` can use `visit_count`. `WHERE` runs before the count exists.

#### A single value inside a filter

`WHERE total_cost = (SELECT MAX(total_cost) FROM encounters)` keeps visits costing 1,000. Use `IN` for multiple values. Match departmental maxima on both department and cost.

## LIVE DEMO!!

[Reconcile the sales join in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/03/demo/02a_sql_basics.ipynb)

## Subqueries and CTEs

A **subquery** nests one query inside another. A **common table expression** (CTE) names a result within one statement.

### Subqueries

`IN` selects eligible patients (the cohort) without multiplying rows.

#### Reference Card: Subqueries

| Pattern | Use case | Example |
| --- | --- | --- |
| `IN` | Membership | `WHERE id IN (SELECT ...)` |
| Scalar subquery | One value | `(SELECT MAX(...))` |

#### Code Snippet: Subquery filter

```sql
SELECT patient_id, age, sex
FROM demographics
WHERE patient_id IN (
    SELECT patient_id
    FROM labs
    WHERE test_name = 'A1C' AND value >= 7.0
);
```

Both 8 and 9 qualify. `IN` selects A’s demographics row once.

`2 NOT IN (1, NULL)` evaluates to unknown. A matching ID check with `NOT EXISTS` keeps 2 because neither value matches.

### CTEs

#### Reference Card: CTEs

| Syntax | Result |
| --- | --- |
| `WITH cohort AS (...)` | Names the result, preserving duplicates |

![IN selects A once with either an inline subquery or a CTE.](media/cohort_membership.svg)

#### Reference Card: Subqueries vs CTEs

| Pattern | Best for | Example |
| --- | --- | --- |
| Subquery | One filter | `WHERE id IN (SELECT ...)` |
| CTE | Reusable steps | `WITH cohort AS (...)` |

#### Code Snippet: CTE for a cohort

```sql
WITH high_a1c AS (
    SELECT patient_id
    FROM labs
    WHERE test_name = 'A1C' AND value >= 7.0
)
SELECT d.patient_id, d.age, d.sex
FROM demographics AS d
INNER JOIN high_a1c AS h
    ON d.patient_id = h.patient_id;
```

`INNER JOIN` returns A twice, once per qualifying lab result.

## Window functions

Window functions keep each visit. `OVER` defines the rows used in each calculation. `PARTITION BY patient_id` restarts the calculation per patient.

| patient_id | encounter_date | total_cost | running_cost |
| --- | --- | --- | --- |
| 101 | 2024-01-10 | 220.00 | 220.00 |
| 101 | 2024-02-03 | 125.00 | 345.00 |
| 101 | 2024-03-02 | 410.00 | 755.00 |

#### Reference Card: Window function patterns

| Function | Use case | Example |
| --- | --- | --- |
| `ROW_NUMBER()` | Visit sequence | 1, 2, 3 |
| `LAG(total_cost)` | Previous cost | `NULL`, 220, 125 |
| `SUM(total_cost)` | Patient total without ordering | 755, 755, 755 |
| `SUM(total_cost)` | Running total | 220, 345, 755 |

#### Code Snippet: Running total per patient

```sql
SELECT patient_id,
    encounter_date,
    total_cost,
    SUM(total_cost) OVER (
        PARTITION BY patient_id
        ORDER BY encounter_date, encounter_id
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS running_cost
FROM encounters
ORDER BY patient_id, encounter_date, encounter_id;
```

This `ROWS` clause includes costs from the first visit through the current visit. `encounter_id` breaks date ties. The final `ORDER BY` controls display.

#### Code Snippet: Rank ties and choose a display order

```sql
SELECT department, patient_id, total_cost,
    DENSE_RANK() OVER (PARTITION BY department ORDER BY total_cost DESC) AS cost_rank,
    ROW_NUMBER() OVER (PARTITION BY department ORDER BY total_cost DESC, encounter_id) AS position
FROM encounters;
```

For costs 900, 900 and 700, `DENSE_RANK` gives 1, 1, 2. `ROW_NUMBER` assigns positions 1, 2, 3 using ID to break ties. Rank inside a CTE and filter outside with `cost_rank = 1` to keep both leaders.

![XKCD: Proxy Variable](media/xkcd_proxy_variable.png)

## Data modification (INSERT, UPDATE, DELETE)

Practice on a scratch copy. `ROLLBACK` cancels changes in the current transaction.

![Preview rows, write, verify counts, then commit or roll back.](media/transaction.svg)

#### Reference Card: Data modification statements

| Statement | Use case | Guardrail |
| --- | --- | --- |
| `INSERT` | Add rows | Name target columns |
| `UPDATE` | Edit rows | Restrict with `WHERE` |
| `DELETE` | Remove rows | Preview with `SELECT` |

### INSERT

#### Code Snippet: Safe insert

```sql
INSERT INTO solution (user, value)
VALUES (1, 'Ada Lovelace');
```

The mystery database’s **trigger** automatically replaces the inserted guess with a verdict.

### UPDATE

#### Reference Card: UPDATE

| Guardrail | Why it helps |
| --- | --- |
| `WHERE` | Without it, every row changes |
| Preview | Confirms affected rows |

#### Code Snippet: Safe update

```sql
UPDATE encounters
SET total_cost = total_cost * 0.9
WHERE department = 'Cardiology';
```

Each run discounts Cardiology costs again, from 100 to 90 to 81.

### DELETE

#### Reference Card: DELETE

| Guardrail | Why it helps |
| --- | --- |
| `SELECT` | Preview affected rows |
| `WHERE` | Restrict deletions |

#### Code Snippet: Targeted delete

```sql
DELETE FROM encounters
WHERE encounter_date < '2010-01-01';
```

January 1 itself and unknown dates both fail the deletion condition.

## CAST

#### Reference Card: CAST

| Function | Purpose | Example |
| --- | --- | --- |
| `CAST` | Convert timestamp to date | `CAST(encounter_date AS DATE)` |

#### Code Snippet: Cast to DATE

```sql
SELECT CAST(encounter_date AS DATE) AS visit_date, COUNT(*) AS visits
FROM encounters
GROUP BY CAST(encounter_date AS DATE)
ORDER BY visit_date;
```

DuckDB drops the time, grouping visits by day. In SQLite, `CAST('2026-10-31' AS DATE)` returns 2026. Use [`date(encounter_date)`](https://www.sqlite.org/lang_datefunc.html) for ISO timestamps there.

## date_part

DuckDB groups January 2024 and January 2025 under month 1.

#### Reference Card: date_part

| Function | Purpose | Example |
| --- | --- | --- |
| `date_part` | Extract month number | `date_part('month', encounter_date)` |

#### Code Snippet: Group by month

```sql
SELECT date_part('month', encounter_date) AS month, COUNT(*) AS visits
FROM encounters
GROUP BY month
ORDER BY month;
```

## DATE_TRUNC

DuckDB retains the year, grouping `2024-01-01` and `2025-01-01` separately.

#### Reference Card: DATE_TRUNC

| Function | Purpose | Example |
| --- | --- | --- |
| `DATE_TRUNC` | Start of month | `DATE_TRUNC('month', encounter_date)` |

#### Code Snippet: Monthly buckets

```sql
SELECT DATE_TRUNC('month', encounter_date) AS month, COUNT(*) AS visits
FROM encounters
GROUP BY month
ORDER BY month;
```

## Views and materialized views

![A cost correction changes the view immediately and the materialized view after refresh.](media/view_refresh.svg)

### Views

#### Reference Card: Views

| Property | Notes |
| --- | --- |
| Stored data | No |
| Query | Reads rows visible to the transaction |

#### Code Snippet: Create a view

```sql
CREATE VIEW high_cost_encounters AS
SELECT encounter_id, patient_id, total_cost
FROM encounters
WHERE total_cost >= 1000;
```

A correction from 1,000 to 900 removes the visit from this view.

### Materialized views

PostgreSQL’s [materialized view](https://www.postgresql.org/docs/current/sql-creatematerializedview.html) keeps the visit until refresh. Saved rows can speed up dashboards but become stale.

#### Reference Card: Materialized views

| Property | Notes |
| --- | --- |
| Stored data | Yes |
| Refresh | Manual or scheduled |

#### Code Snippet: Create a materialized view in PostgreSQL

```sql
CREATE MATERIALIZED VIEW high_cost_encounters_mv AS
SELECT encounter_id, patient_id, total_cost
FROM encounters
WHERE total_cost >= 1000;
```

## Performance basics

`EXPLAIN` shows the physical plan. DuckDB’s `EXPLAIN ANALYZE` runs and times each step.

![Time each step, change one thing and verify results before comparing speed.](media/query_plan.svg)

![XKCD: Complexity Analysis](media/xkcd_complexity_analysis.png)

#### Reference Card: Performance checklist

| Tip | Why it helps |
| --- | --- |
| Filter early | Smaller joins and groups |
| Select fewer columns | Less memory |
| Consider indexes | Faster selective lookups |
| Inspect plans | Spot scans and costly joins |

#### Code Snippet: Explain a query

```sql
EXPLAIN
SELECT department, COUNT(*)
FROM encounters
GROUP BY department;
```

DuckDB reads only `department` here. SQLite’s `EXPLAIN QUERY PLAN` lists scans and indexes.

## SQL + Python workflows

Filter and aggregate in SQL so the pandas result fits in memory.

### SQL for reduction

#### Reference Card: Reduction patterns

| Pattern | Goal | Example |
| --- | --- | --- |
| Filter | Keep cohort | `WHERE age >= 18` |
| Aggregate | Summarize | `GROUP BY department` |

#### Code Snippet: Reduce before pandas

```sql
SELECT department, COUNT(*) AS visit_count
FROM encounters
WHERE encounter_date >= '2024-01-01'
GROUP BY department;
```

Excluding December’s Cardio visit leaves two visits per department. `query` holds this SQL string.

### Python for analysis

#### Reference Card: pandas entry points

| Method | When to use |
| --- | --- |
| `pd.read_sql` | SQLAlchemy connections |
| `fetch_df` | DuckDB result to DataFrame |

#### Code Snippet: pandas from SQLAlchemy

```python
import pandas as pd
from os import environ
from sqlalchemy import create_engine

engine = create_engine(environ["DATABASE_URL"])
report = pd.read_sql(query, engine)
```

`DATABASE_URL` keeps credentials outside the notebook. Match the driver to the SQL dialect.

### SQLite connections

#### Reference Card: SQLite

| Tool | Usage |
| --- | --- |
| `sqlite3.connect` | `sqlite3.connect("clinic.sqlite")` |
| `pd.read_sql_query` | `pd.read_sql_query(query, conn)` |

#### Code Snippet: SQLite to pandas

```python
import sqlite3
import pandas as pd
from contextlib import closing

with closing(sqlite3.connect("clinic.sqlite")) as conn:
    report = pd.read_sql_query(query, conn)
```

`closing` closes SQLite connections. `with conn:` manages transactions and leaves connections open.

Use the resulting DataFrame for pandas plots or scikit-learn predictions.

#### Reference Card: pandas interop

| Method | Usage |
| --- | --- |
| `pd.read_sql` | `pd.read_sql(query, connection)` |
| DuckDB to pandas | `con.sql(query).df()` |
| Save results | `report.to_parquet("outputs/report.parquet")` |

#### Code Snippet: DuckDB to DataFrame

Close any earlier JupySQL connection with `%sql --close duckdb:///clinic.duckdb`. DuckDB rejects concurrent connections with conflicting settings.

```python
import duckdb

with duckdb.connect("clinic.duckdb") as con:
    report = con.execute(query).fetch_df()
```

Compare counts by department because SQL guarantees no order without `ORDER BY`.

## LIVE DEMO!!!

[Compare market leaders in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/03/demo/03a_complex_queries.ipynb)

## Advanced SQL patterns (optional)

### NULLIF for safe division

`NULLIF(denominator, 0)` turns zero into `NULL`. In SQLite, `1.0 * 3 / 4` avoids integer division and returns 0.75.

#### Reference Card: NULLIF

| Function | Purpose | Example |
| --- | --- | --- |
| `NULLIF` | Return NULL on match | `NULLIF(denominator, 0)` |

#### Code Snippet: Safe rate

```sql
SELECT 1.0 * numerator / NULLIF(denominator, 0) AS rate
FROM metrics;
```

### ORDER BY NULLS FIRST/LAST

#### Reference Card: NULL ordering

| Clause | Purpose | Example |
| --- | --- | --- |
| `NULLS FIRST` | NULLs at top | `ORDER BY value NULLS FIRST` |
| `NULLS LAST` | NULLs at end | `ORDER BY value NULLS LAST` |

#### Code Snippet: Explicit NULL ordering

```sql
SELECT patient_id, value
FROM labs
WHERE test_name = 'A1C'
ORDER BY value NULLS LAST;
```

Explicit ordering gives `8, 9, NULL` in both SQLite and DuckDB.

### LIMIT and OFFSET

Sorting by unique encounter IDs returns rows 101 through 150 consistently on unchanged data.

#### Reference Card: Pagination

| Clause | Purpose | Example |
| --- | --- | --- |
| `LIMIT` | Cap rows | `LIMIT 50` |
| `OFFSET` | Skip rows | `OFFSET 100` |

#### Code Snippet: Page through results

```sql
SELECT encounter_id, patient_id
FROM encounters
ORDER BY encounter_id
LIMIT 50 OFFSET 100;
```

### INSERT ... SELECT

The existing snapshot table receives visits costing 1,000 or more.

#### Reference Card: INSERT SELECT

| Pattern | Purpose | Example |
| --- | --- | --- |
| `INSERT ... SELECT` | Load from query | `INSERT INTO t SELECT ...` |

#### Code Snippet: Insert cohort

```sql
INSERT INTO high_cost_snapshot (encounter_id, patient_id, total_cost)
SELECT encounter_id, patient_id, total_cost FROM encounters
WHERE total_cost >= 1000;
```

### UPDATE ... FROM

Require one row per department ID so each visit matches only one name.

#### Reference Card: UPDATE FROM

| Pattern | Purpose | Example |
| --- | --- | --- |
| `UPDATE ... FROM` | Join-based update | `UPDATE t SET ... FROM s WHERE ...` |

#### Code Snippet: Update with join

```sql
UPDATE encounters AS e
SET department = d.department
FROM departments AS d
WHERE e.department_id = d.department_id;
```
