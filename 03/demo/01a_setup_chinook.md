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

# Demo 1. Find the invoice total

Nina needs the store's reported sales before comparing genres. Inspect a read-only copy of Chinook and decide which table supplies the baseline. The setup uses the shipped course database, or downloads the same pinned copy if the notebook is opened on its own.

```python
%pip install -q pandas
```

```python
import hashlib
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import pandas as pd
from IPython.display import display

database = Path("chinook.sqlite")
if not database.is_file():
    database = Path("03/demo/chinook.sqlite")
if not database.is_file():
    workspace = TemporaryDirectory()
    database = Path(workspace.name) / "chinook.sqlite"
    revision = "cb57dc999520373c63f206d9b80152dc0a69b8e8"
    url = f"https://raw.githubusercontent.com/christopherseaman/datasci_223/{revision}/03/demo/chinook.sqlite"
    with urlopen(url, timeout=30) as response:
        database.write_bytes(response.read())

expected = "d6c11e2ccda2a36883af57f031f76fbd55e247f3be1710c4c8aaa72ec06a18cb"
assert hashlib.sha256(database.read_bytes()).hexdigest() == expected
connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)

def query(statement, parameters=()):
    return pd.read_sql_query(statement, connection, params=parameters)
```

## Read the schema and inspect representative rows

Use the first two tables below to find the table with one row per invoice. Edit the SQL inside `query("""...""")`. Python displays the tables SQLite returns.

```python
display(query("""
SELECT name
FROM sqlite_master
WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
ORDER BY name
"""))
display(query("PRAGMA table_info(invoices)")[["name", "type", "pk"]])
display(query("""
SELECT InvoiceId, BillingCountry, Total
FROM invoices
WHERE BillingCountry = 'Sweden'
ORDER BY InvoiceId
LIMIT 5
"""))
```

The table names identify the plausible invoice and item tables. The primary-key marker on InvoiceId tells us a row in invoices represents one invoice. The five preview rows represent Swedish invoices only.

Change the preview to find Swedish invoices of at least $5. Use `LIKE 'Swe%'` and `AND Total >= 5`. Remove `LIMIT` to see every match. Expect invoice IDs 87, 271, and 326. Which part of the query would you change to preview a different market?

## Measure the full store total

```python
baseline = query("SELECT COUNT(*) AS invoices, ROUND(SUM(Total), 2) AS revenue FROM invoices")
display(baseline)
assert baseline.iloc[0].to_dict() == {"invoices": 412, "revenue": 2328.60}
```

Report 412 invoices and $2,328.60 to Nina. The baseline has no `WHERE` clause because the question covers the whole store. The item table lets you find which genre earned each part of that total.
