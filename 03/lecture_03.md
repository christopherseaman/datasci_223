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

Structured Query Language (SQL) works with tables of rows and columns. Counting rows in an encounter table measures visits. A single patient can contribute many visits.

| Where SQL shows up | What you use it for |
| --- | --- |
| EHR reporting | Cohorts, encounters, lab results |
| Claims data | Cost summaries, utilization, billing audits |
| Research datasets | Cleaning, joining, aggregating |
| Analytics stacks | ELT pipelines (extract → load → transform), dashboards, scheduled reports |

![XKCD: Data Point](media/xkcd_data_point.png)

#### Reference Card: Why SQL matters

| Strength | Why it helps in practice |
| --- | --- |
| Declarative | SQL describes the result. The database chooses a plan. |
| Scalable | The database can summarize millions of visits before Python loads the result. |
| Transferable | Similar syntax across DuckDB, SQLite, PostgreSQL |
| Composable | Queries can be layered and reused |

#### Code Snippet: Smallest useful query

```sql
SELECT patient_id, age, sex
FROM demographics
LIMIT 5;
```

`SELECT` picks three columns. Without `ORDER BY`, `LIMIT 5` can return any five rows.

## SQL in notebooks (JupySQL + DuckDB/SQLite)

DuckDB and SQLite run inside Python. DuckDB specializes in analytics on CSV and Parquet files. Python includes `sqlite3`.

The demos’ `query(sql)` helper returns a pandas DataFrame from SQLite. JupySQL adds notebook commands called **magics** for writing SQL directly in cells. The examples below assume existing tables and show alternative ways to connect.

### JupySQL magics

In a new local project, `uv add duckdb duckdb-engine jupysql pandas==3.0.5` records the dependencies. Select the project kernel before loading JupySQL.

#### Reference Card: JupySQL magics

| Magic | Use case | Example |
| --- | --- | --- |
| `%sql` | Single-line query | `%sql SELECT COUNT(*) FROM labs` |
| `%%sql` | Multi-line query | `%%sql` (cell header) |

#### Code Snippet: One-line query on a connected database

```python
%sql SELECT COUNT(*) FROM labs
```

`COUNT(*)` counts all lab records, including those with missing results.

### DuckDB and SQLite connections

SQLAlchemy connects JupySQL to different engines. Each expects its own file format. A typo in a path can create a perfectly good empty database.

#### Reference Card: Local connections

| Engine | Connection string | Notes |
| --- | --- | --- |
| DuckDB | `duckdb:///clinic.duckdb` | Fast analytics on local files |
| SQLite | `sqlite:///clinic.sqlite` | Portable file-based database |

#### Code Snippet: Connect to DuckDB

```python
%load_ext sql
%sql duckdb:///clinic.duckdb
```

In SQLite, `SELECT name FROM sqlite_master WHERE type = 'table'` lists tables. `PRAGMA table_info(invoices)` lists columns. A positive `pk` marks a column’s position in the primary key that identifies each row.

### DuckDB + SQLite attachments

DuckDB can query a SQLite file directly through the SQLite extension.

#### Reference Card: DuckDB SQLite attach

| Step | Purpose | Example |
| --- | --- | --- |
| Install scanner | Fetch SQLite extension | `INSTALL sqlite` |
| Attach DB | Connect file for reading | `ATTACH 'chinook.sqlite' AS chinook (TYPE SQLITE, READ_ONLY)` |
| List tables | Inspect schema | `SHOW TABLES FROM chinook` |

#### Code Snippet: Attach SQLite in DuckDB

```sql
INSTALL sqlite;
LOAD sqlite;
ATTACH 'chinook.sqlite' AS chinook (TYPE SQLITE, READ_ONLY);
SHOW TABLES FROM chinook;
```

The list includes `invoices` and `invoice_items`. The prefix in `chinook.invoices` identifies the attached database.

### SQL results in pandas

![SQL and pandas both count five rows but find only four distinct names.](media/sql_to_pandas.png)

Alice appears twice. Both rows contribute to the sum of 355,000, but `DISTINCT Name` returns Alice once.

#### Reference Card: Notebook setup

| Step | Command |
| --- | --- |
| Load magic | `%load_ext sql` |
| Connect (DuckDB) | `%sql duckdb:///clinic.duckdb` |
| Connect (SQLite) | `%sql sqlite:///clinic.sqlite` |
| Capture one line | `result = %sql SELECT * FROM labs LIMIT 5` |
| Capture a cell | `%%sql result <<` on the first line |
| Return DataFrame | `result.DataFrame()` |

#### Code Snippet: Preview from the connected database

```python
%%sql
SELECT * FROM demographics
LIMIT 5;
```

`%%sql` must start its own cell. `*` selects every column.

#### Code Snippet: Capture one line

```python
result = %sql SELECT * FROM demographics LIMIT 5
preview = result.DataFrame()
```

By default JupySQL captures a result set. `.DataFrame()` converts those same rows to pandas.

#### Code Snippet: Capture a whole cell

```python
%%sql invoice_counts <<
SELECT BillingCountry, COUNT(*) AS invoice_count
FROM chinook.invoices
GROUP BY BillingCountry
ORDER BY invoice_count DESC, BillingCountry
```

`invoice_counts.DataFrame()` returns one count per country. `DESC` puts the largest counts first.

### Querying DataFrames with SQL

DuckDB’s **replacement scan** reads a DataFrame by name when no database table matches. With JupySQL, `python_scan_all_frames` lets DuckDB find variables in the notebook.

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

Without a date filter, Cardio has three encounters and Neuro has two.

## SQL basics

`WHERE` keeps rows where the condition evaluates to true. Both false and unknown drop out.

### Comments, semicolons, and NULLs

Semicolons separate statements. `--` starts a line comment. Even `NULL = NULL` evaluates to unknown.

| Value | Interpretation | Correct check |
| --- | --- | --- |
| `NULL` | Missing value | `IS NULL` / `IS NOT NULL` |
| Empty string | Present but blank | `= ''` |
| Zero | Numeric value | `= 0` |

#### Reference Card: NULL handling

| Pattern | Example | Notes |
| --- | --- | --- |
| Check missing | `WHERE value IS NULL` | Keep records without results |
| Fill missing | `COALESCE(test_name, 'unknown')` | Supply a display label |
| Require a result | `WHERE value IS NOT NULL` | Keep measured values, including zero |

#### Code Snippet: NULL safe filtering

```sql
SELECT patient_id, test_name, value
FROM labs
WHERE value IS NOT NULL
ORDER BY test_name;
```

For three A1C records `(A, 8)`, `(A, 9)` and `(B, NULL)`, only A’s two results remain.

### COALESCE

`COALESCE` returns the first nonmissing argument. Filling B’s missing lab result with zero would change the mean from 8.5 to 5.67.

#### Reference Card: COALESCE

| Function | Purpose | Example |
| --- | --- | --- |
| `COALESCE` | Default for missing text | `COALESCE(test_name, 'unknown')` |

#### Code Snippet: Label missing results for display

```sql
SELECT patient_id, value, COALESCE(CAST(value AS VARCHAR), 'missing') AS display_value
FROM labs;
```

`CAST` converts the number to text for display. The original `value` stays numeric for analysis.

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
| `DISTINCT` | Unique combinations of selected columns | `SELECT DISTINCT department` |

#### Reference Card: WHERE operators

| Operator | Purpose | Example |
| --- | --- | --- |
| Comparisons | Match values | `age >= 18` |
| Logical | Combine conditions | `age >= 18 AND sex = 'F'` |
| `IN` | Match a set | `department IN ('ER', 'ICU')` |
| `BETWEEN` | Include both endpoints | `total_cost BETWEEN 100 AND 500` |
| `LIKE` | Pattern match | `test_name LIKE '%A1C%'` |

![A search for a habitable planet returns Earth.](../02/media/xkcd_3311.png)

Earth passes every filter. `<>` means “not equal”, so adding `AND star <> 'Sol'` excludes our solar system.

#### Code Snippet: Basic filtering

```sql
SELECT encounter_id, patient_id, department, total_cost
FROM encounters
WHERE total_cost >= 500
ORDER BY total_cost DESC, encounter_id
LIMIT 5;
```

All three visits qualify. Patient 2010 comes first at 1,500. `encounter_id` breaks ties in cost. Adding `AND department = 'Emergency'` keeps patients 2010 and 2006.

### CASE WHEN

`CASE` uses the first true condition. Put the narrowest age category first.

#### Reference Card: CASE WHEN

| Pattern | Purpose | Example |
| --- | --- | --- |
| `CASE WHEN ... THEN ... END` | Conditional logic | `CASE WHEN age >= 65 THEN 'senior' END` |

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

Both comparisons pass at 65, giving `'senior'`. Omitting the missingness check misclassifies unknown ages as `'minor'`.

### COUNT(DISTINCT ...)

`COUNT(*)` counts rows. `COUNT(column)` skips nulls. Adding `DISTINCT` counts each known value once.

#### Reference Card: COUNT DISTINCT

| Expression | For `(A, 8)`, `(A, 9)` and `(B, NULL)` |
| --- | --- |
| `COUNT(*)` | All three A1C records |
| `COUNT(value)` | Two measured results, both for A |
| `COUNT(DISTINCT patient_id)` | Two known patients, A and B |

#### Code Snippet: Unique patients per department

```sql
SELECT department, COUNT(DISTINCT patient_id) AS unique_patients
FROM encounters
GROUP BY department;
```

A patient visiting two departments contributes once to each department’s count.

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

The three sample encounters yield Cardiology and Emergency. Adding `patient_id` to the selection restores three distinct combinations.

Without `GROUP BY`, a single aggregate summarizes the entire input. `ROUND(SUM(total_cost), 2)` returns 3,040.00 for these three visits.

### IN vs EXISTS

`IN` tests membership in a list or query result. `EXISTS` tests whether a nested query returns any rows. A **correlated subquery** refers to a column from the outer query.

#### Reference Card: IN vs EXISTS

| Tool | Best for | Example |
| --- | --- | --- |
| `IN` | Small list or subquery | `WHERE id IN (SELECT ...)` |
| `EXISTS` | Correlated checks | `WHERE EXISTS (SELECT 1 ...)` |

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

`d` and `l` are table aliases. Two lab matches select the demographics row once. `SELECT 1` suffices because `EXISTS` tests only for a match.

### LIKE vs ILIKE

`%` matches zero or more characters. `_` matches exactly one. `'Swe%'` matches any string beginning with `Swe`, including Sweden.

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

Both engines match `HbA1c` and `A1C` because `LOWER` normalizes these letters. SQLite has no `ILIKE` operator.

## LIVE DEMO!

[Find the invoice total in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/03/demo/01a_setup_chinook.ipynb)

## Importing data and defining tables

DuckDB can query files directly or copy their contents into database tables.

![Check identifiers and dates before saving a reusable DuckDB table.](media/duckdb_import.svg)

### DuckDB `read_csv_auto`

`read_csv_auto` samples the file to infer column types. Check identifiers before trusting the inferred types.

#### Reference Card: `read_csv_auto` (DuckDB)

| Feature | Benefit | Example |
| --- | --- | --- |
| Auto schema | Fast exploration | `SELECT * FROM read_csv_auto('file.csv')` |

#### Code Snippet: Quick CSV scan

```sql
SELECT * FROM read_csv_auto('demographics.csv') LIMIT 5;
```

An integer column loses leading zeros. Set `types = {'patient_id': 'VARCHAR'}` in the reader to preserve IDs like `'00123'`.

### DuckDB `read_parquet`

Parquet records column types in the file. Selecting two columns lets DuckDB skip the others.

#### Reference Card: `read_parquet` (DuckDB)

| Feature | Benefit | Example |
| --- | --- | --- |
| Columnar reads | Faster analytics | `SELECT * FROM read_parquet('file.parquet')` |

#### Code Snippet: Parquet scan

```sql
SELECT patient_id, encounter_date FROM read_parquet('encounters.parquet');
```

### COPY for bulk load

`COPY` appends rows to an existing table. Check the file’s column order against the destination first.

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

`HEADER true` skips the header row. Loading the same file twice can double the records unless a constraint rejects duplicates.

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

Ordering by unique patient ID aligns both exports from the same source.

### CREATE TABLE and COPY

Declare the schema before loading when an unexpected type should stop the import.

#### Reference Card: CREATE TABLE and COPY

| Command | Effect |
| --- | --- |
| `CREATE TABLE` | Define columns and types |
| `COPY` | Load records into those columns |

#### Code Snippet: Create table + load

```sql
CREATE TABLE demographics (
    patient_id VARCHAR,
    age INTEGER,
    sex TEXT
);
COPY demographics FROM 'demographics.csv' (FORMAT CSV, HEADER true);
```

The text ID keeps `00123` intact. An age of `'unknown'` fails conversion to `INTEGER`.

#### Reference Card: Common import patterns

| Pattern | Use case | Example |
| --- | --- | --- |
| `read_csv_auto` | Quick CSV exploration | `SELECT * FROM read_csv_auto('file.csv')` |
| `read_parquet` | Fast columnar reads | `SELECT * FROM read_parquet('file.parquet')` |
| `CREATE TABLE AS` | Persist results | `CREATE TABLE t AS SELECT ...` |
| `COPY` | Fast bulk load | `COPY t FROM 'file.csv' (HEADER true)` |

#### Code Snippet: Create table from CSV

```sql
CREATE TABLE demographics AS
SELECT * FROM read_csv_auto('demographics.csv');
```

This alternative creates the table in one statement using the query’s inferred types.

## Filtering and aggregation

Grouping visits by department changes the **grain** to one row per department.

### WHERE vs HAVING

#### Reference Card: WHERE vs HAVING

| Clause | Applies to | Example |
| --- | --- | --- |
| `WHERE` | Rows before grouping | `WHERE encounter_date >= '2024-01-01'` |
| `HAVING` | Groups after `GROUP BY` | `HAVING COUNT(*) >= 6` |

### GROUP BY and aggregates

`COUNT(*)` includes visits with missing costs. `AVG(total_cost)` divides by the number with recorded costs.

#### Reference Card: Aggregates

| Function | Purpose | Example |
| --- | --- | --- |
| `COUNT` | Row counts | `COUNT(*)` |
| `AVG` | Mean | `AVG(total_cost)` |
| `SUM` | Totals | `SUM(total_cost)` |
| `MAX` | Largest recorded value | `MAX(total_cost)` |

![WHERE keeps 24 visits. GROUP BY creates three departments. HAVING keeps two with at least six visits.](media/filter_groups.svg)

The department counts below include all 24 visits before `HAVING`.

| Department | Visit count | Avg cost |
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

Oncology drops out with only five visits. SQL returns two summary rows, Cardiology then Primary Care. The same size rule in pandas `GroupBy.filter` keeps 19 individual visits.

The cutoff removes the department with the highest average cost. Generalizing from the two remaining departments to the whole hospital risks [selection bias](media/xkcd_selection_bias.png).

### ROUND

Round after aggregation. Rounding each visit first can change the reported average.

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

An average of 812.496 rounds to 812.50. Trailing zeros depend on display formatting.

## Joins: combine tables safely

Each matching pair creates a row. Two visits joined to three labs on patient ID alone produce six rows. Summing visit costs after that join triples the total.

### Joins

Check the side that should supply one match. Many encounters per patient make sense. Many demographic matches per encounter suggest duplicate records.

#### Reference Card: Join checks

| Check | Why it matters | Quick test |
| --- | --- | --- |
| Key uniqueness | Identify repeats and missing IDs | Compare `COUNT(*)`, `COUNT(key)` and `COUNT(DISTINCT key)` |
| Row counts | Detect unexpected growth | Compare row counts before and after the join |
| Totals | Detect repeated contributions | Sum each visit’s cost once |

#### Code Snippet: Pre-join key check

```sql
SELECT COUNT(*) AS visits, COUNT(patient_id) AS known_ids,
       COUNT(DISTINCT patient_id) AS patients
FROM encounters;
```

IDs `A, A, B, NULL` give counts 4, 3 and 2. One ID is missing and one repeats.

### Join types

Shading shows which keys survive. Repeated keys can multiply rows.

![Join types](media/join_types.png)

#### Reference Card: Join types

| Join | Keeps rows from | When to use |
| --- | --- | --- |
| `INNER JOIN` | Both tables | Only matched records |
| `LEFT JOIN` | Left table | Keep all patients, add matches |
| `RIGHT JOIN` | Right table | Rare in analytics |
| `FULL JOIN` | Both tables | Audits, reconciliation |

An SQL equality join on IDs `[7, NULL]` in both tables matches only 7. A pandas merge also pairs the two missing IDs.

#### Code Snippet: Encounter + demographics

```sql
SELECT e.encounter_id, e.department, d.age, d.sex
FROM encounters AS e
LEFT JOIN demographics AS d
    ON e.patient_id = d.patient_id;
```

An unmatched encounter has `NULL` in `age` and `sex`. Test `d.patient_id IS NULL` for a missing match because matched patients can lack age too.

### ON vs USING

In a `LEFT JOIN`, conditions in `ON` restrict which records match while keeping every row on the left.

#### Reference Card: ON vs USING

| Syntax | Best for | Example |
| --- | --- | --- |
| `ON` | Different column names or conditions | `ON e.patient_id = d.patient_id` |
| `USING` | Same column name in both tables | `USING (patient_id)` |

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

Moving the test filter to `WHERE` removes C because `NULL = 'A1C'` is unknown.

### UNION ALL

`UNION ALL` stacks results by column position. `UNION` removes duplicates across the selected columns.

#### Reference Card: UNION ALL

| Operator | Purpose | Example |
| --- | --- | --- |
| `UNION ALL` | Stack results | `SELECT ... UNION ALL SELECT ...` |

#### Code Snippet: Stack row counts

```sql
SELECT 'encounters' AS table_name, COUNT(*) AS rows FROM encounters
UNION ALL
SELECT 'labs', COUNT(*) FROM labs
ORDER BY table_name;
```

Each count contributes one row. With two identical rows containing only patient ID 101, `UNION ALL` keeps both and `UNION` returns one.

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

An unknown age fails this eligibility check because SQL cannot establish that it reaches 18.

### Execution order

**Logical order** explains which rows each clause sees. The database can choose a different physical plan that gives the same answer.

![SQL execution order](media/reading_sql.png)

#### Reference Card: Execution order (simplified)

| Order | Clause | Visits by department and cost |
| --- | --- | --- |
| 1 | `FROM` + optional `JOIN` | A has 400, 550, 600, 700. B has 900, 1,000. |
| 2 | `WHERE` | Five visits cost over 500 |
| 3 | `GROUP BY` | A has three qualifying visits, B has two |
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

`ORDER BY` can use the alias `visit_count`. `WHERE` cannot filter on that count because grouping has yet to happen.

#### A single value inside a filter

`WHERE total_cost = (SELECT MAX(total_cost) FROM encounters)` keeps visits at the maximum cost, 1,000. A grouped subquery can return several values. Use `IN` to test list membership or join on both cost and department for departmental maxima.

## LIVE DEMO!!

[Reconcile the sales join in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/03/demo/02a_sql_basics.ipynb)

## Subqueries and CTEs

A **subquery** is a query nested inside another statement. A **common table expression** (CTE) names a query result for use within that statement.

### Subqueries

A cohort is a group of eligible patients. `IN` preserves the grain of the starting table.

#### Reference Card: Subqueries

| Pattern | Use case | Example |
| --- | --- | --- |
| `IN (SELECT ...)` | Filter by a derived set | `WHERE id IN (SELECT ...)` |
| Scalar subquery | Single value in `SELECT` | `(SELECT MAX(...))` |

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

Patient A qualifies twice with values 8 and 9, but `IN` selects A’s demographics row once.

With roster IDs 1 and 2, `NOT IN (1, NULL)` returns neither. The comparison for 2 remains unknown. `NOT EXISTS` with a matching ID condition keeps 2 because no row matches it.

### CTEs

Use `WITH` to name a step. A name alone changes nothing about duplicates.

#### Reference Card: CTEs

| Feature | Benefit | Example |
| --- | --- | --- |
| `WITH name AS (...)` | Reuse readable steps | `WITH cohort AS (...)` |

![A membership test selects A once whether the qualifying records are inline or named in a CTE.](media/cohort_membership.svg)

#### Reference Card: Subqueries vs CTEs

| Pattern | Best for | Example |
| --- | --- | --- |
| Subquery | Small, single use logic | `WHERE id IN (SELECT ...)` |
| CTE | Multi-step, readable logic | `WITH cohort AS (...)` |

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

| Use of `high_a1c` | Rows for A | Cause |
| --- | ---: | --- |
| `WHERE d.patient_id IN (SELECT patient_id FROM high_a1c)` | 1 | Membership test |
| `INNER JOIN high_a1c` as written | 2 | One match per qualifying result |
| Same join with `SELECT DISTINCT patient_id` inside the CTE | 1 | One match per patient |

## Window functions

Window functions calculate across related rows while retaining individual visits. `OVER` defines which rows enter the calculation. `PARTITION BY patient_id` restarts it for each patient.

| patient_id | encounter_date | total_cost | running_cost |
| --- | --- | --- | --- |
| 101 | 2024-01-10 | 220.00 | 220.00 |
| 101 | 2024-02-03 | 125.00 | 345.00 |
| 101 | 2024-03-02 | 410.00 | 755.00 |

#### Reference Card: Window function patterns

| Function | Use case | Example |
| --- | --- | --- |
| `ROW_NUMBER()` | Sequence by visit date and ID | 1, 2, 3 |
| `LAG(total_cost)` | Cost of previous visit | `NULL`, 220, 125 |
| `SUM(total_cost)` | Total with only `PARTITION BY patient_id` | 755, 755, 755 |
| `SUM(total_cost)` | Running total through each visit | 220, 345, 755 |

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

`ROWS` here includes the first visit through the current row. If the first two visits shared a date, ordering by date alone with the default window would give 345 twice. The encounter ID breaks ties. The final `ORDER BY` controls display.

#### Code Snippet: Rank ties and choose a display order

```sql
SELECT department, patient_id, total_cost,
    DENSE_RANK() OVER (PARTITION BY department ORDER BY total_cost DESC) AS cost_rank,
    ROW_NUMBER() OVER (PARTITION BY department ORDER BY total_cost DESC, encounter_id) AS position
FROM encounters;
```

Costs 900, 900 and 700 have ranks 1, 1 and 2. `ROW_NUMBER` gives positions 1, 2 and 3. Define ranks in a CTE, then filter by `cost_rank = 1` outside it to keep both leaders.

![XKCD: Proxy Variable](media/xkcd_proxy_variable.png)

## Data modification (INSERT, UPDATE, DELETE)

Practice writes on a scratch copy. In an explicit transaction, `ROLLBACK` cancels uncommitted changes.

![Preview and check a write inside a transaction before committing or rolling it back.](media/transaction.svg)

#### Reference Card: Data modification statements

| Statement | Use case | Guardrail |
| --- | --- | --- |
| `INSERT` | Add rows | Use explicit column lists |
| `UPDATE` | Edit rows | Always include a `WHERE` |
| `DELETE` | Remove rows | Preview with `SELECT` first |

### INSERT

`INSERT` adds one row here. The column list fixes the meaning of each value.

#### Code Snippet: Safe insert

```sql
INSERT INTO solution (user, value)
VALUES (1, 'Ada Lovelace');
```

The mystery database uses a **trigger**, SQL that runs automatically after an insert. The saved value becomes a verdict.

### UPDATE

#### Reference Card: UPDATE

| Guardrail | Why it helps |
| --- | --- |
| Restrict rows with `WHERE` | An omitted filter updates the whole table |
| Preview first | Confirms target rows |

#### Code Snippet: Safe update

```sql
UPDATE encounters
SET total_cost = total_cost * 0.9
WHERE department = 'Cardiology';
```

An initial cost of 100 becomes 90. A second run discounts it again to 81.

### DELETE

#### Reference Card: DELETE

| Guardrail | Why it helps |
| --- | --- |
| Preview with `SELECT` | Validate target rows |
| Limit scope | Avoid accidental full delete |

#### Code Snippet: Targeted delete

```sql
DELETE FROM encounters
WHERE encounter_date < '2010-01-01';
```

The strict inequality retains January 1 itself and visits with an unknown date.

## CAST

In DuckDB, casting a timestamp to `DATE` removes the time before grouping.

#### Reference Card: CAST

| Function | Purpose | Example |
| --- | --- | --- |
| `CAST` | Convert types | `CAST(encounter_date AS DATE)` |

#### Code Snippet: Cast to DATE

```sql
SELECT CAST(encounter_date AS DATE) AS visit_date, COUNT(*) AS visits
FROM encounters
GROUP BY CAST(encounter_date AS DATE)
ORDER BY visit_date;
```

In SQLite, `CAST('2026-10-31' AS DATE)` returns the integer 2026. Use [`date(encounter_date)`](https://www.sqlite.org/lang_datefunc.html) for ISO timestamps in SQLite.

## date_part

DuckDB’s `date_part('month', encounter_date)` returns the month number. January 2024 and January 2025 both contribute to month 1.

#### Reference Card: date_part

| Function | Purpose | Example |
| --- | --- | --- |
| `date_part` | Extract date parts | `date_part('month', encounter_date)` |

#### Code Snippet: Group by month

```sql
SELECT date_part('month', encounter_date) AS month, COUNT(*) AS visits
FROM encounters
GROUP BY month
ORDER BY month;
```

## DATE_TRUNC

DuckDB’s `DATE_TRUNC` retains the year. The same visits produce separate groups for `2024-01-01` and `2025-01-01`.

#### Reference Card: DATE_TRUNC

| Function | Purpose | Example |
| --- | --- | --- |
| `DATE_TRUNC` | Time buckets | `DATE_TRUNC('month', encounter_date)` |

#### Code Snippet: Monthly buckets

```sql
SELECT DATE_TRUNC('month', encounter_date) AS month, COUNT(*) AS visits
FROM encounters
GROUP BY month
ORDER BY month;
```

## Views and materialized views

![After a cost falls below 1,000, a view drops the visit and a materialized view keeps it until refresh.](media/view_refresh.svg)

### Views

#### Reference Card: Views

| Property | Notes |
| --- | --- |
| Stored data | No |
| Refresh | Each query reads the underlying data visible to its transaction |

#### Code Snippet: Create a view

```sql
CREATE VIEW high_cost_encounters AS
SELECT encounter_id, patient_id, total_cost
FROM encounters
WHERE total_cost >= 1000;
```

When a visit’s cost falls from 1,000 to 900, a new query sees it leave the view.

### Materialized views

In PostgreSQL, a [materialized view](https://www.postgresql.org/docs/current/sql-creatematerializedview.html) keeps that same visit until the next refresh. Reading the saved rows can speed up dashboards at the cost of stale results.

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

`EXPLAIN` shows the database’s physical plan. DuckDB’s `EXPLAIN ANALYZE` executes the statement and measures each step.

![Measure the expensive step, change one thing and confirm matching results before comparing speed.](media/query_plan.svg)

![XKCD: Complexity Analysis](media/xkcd_complexity_analysis.png)

#### Reference Card: Performance checklist

| Tip | Why it helps |
| --- | --- |
| Filter early | Less data to join and aggregate |
| Select only needed columns | Reduces memory usage |
| Consider indexes | Speed up selective lookups |
| Inspect query plans | Identify full scans and expensive joins |

#### Code Snippet: Explain a query

```sql
EXPLAIN
SELECT department, COUNT(*)
FROM encounters
GROUP BY department;
```

DuckDB needs only `department` for this grouped count. SQLite’s `EXPLAIN QUERY PLAN` lists scans and index use.

## SQL + Python workflows

Filter and aggregate in SQL before loading the result into pandas. The result still has to fit in memory.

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

The filter removes the December Cardio visit from the five example rows. Both departments now have two visits. `query` below holds this SQL string.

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

`DATABASE_URL` supplies the connection settings, including any credentials, outside the notebook. The database driver must match the URL’s dialect.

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

`closing` closes the SQLite connection. A plain `with conn:` manages transactions but leaves the connection open.

| Step | Tool | Output |
| --- | --- | --- |
| Query | SQL | Table of filtered rows |
| Analyze | pandas | DataFrame, plots |
| Model | sklearn | Features, predictions |

#### Reference Card: pandas interop

| Method | Usage |
| --- | --- |
| `pd.read_sql` | `pd.read_sql(query, connection)` |
| DuckDB to pandas | `con.sql(query).df()` |
| Save results | `report.to_parquet("outputs/report.parquet")` |

#### Code Snippet: DuckDB to DataFrame

In a notebook, close the earlier JupySQL connection with `%sql --close duckdb:///clinic.duckdb` before reopening the file. DuckDB rejects simultaneous connections with conflicting settings.

```python
import duckdb

with duckdb.connect("clinic.duckdb") as con:
    report = con.execute(query).fetch_df()
```

Compare counts by department across connections because this query specifies no row order.

## LIVE DEMO!!!

[Compare market leaders in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/26-review/03/demo/03a_complex_queries.ipynb)

## Advanced SQL patterns (optional)

### NULLIF for safe division

`NULLIF` turns a zero denominator into `NULL`. Multiplying by `1.0` avoids integer division in SQLite, so 3 divided by 4 returns 0.75.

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

An explicit null order keeps missing results at the same end in SQLite and DuckDB.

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

The A1C values appear in the order `8, 9, NULL`.

### LIMIT and OFFSET

Use a unique ordering key for reproducible pages. On a fixed table this query returns rows 101 through 150 when available.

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

Insert eligible visits into an existing snapshot table. A visit costing exactly 1,000 qualifies.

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

Each matched visit receives its department’s name. Require one source row per department ID to avoid ambiguous updates.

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
