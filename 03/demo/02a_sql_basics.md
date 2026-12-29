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

# Demo 2. Reconcile the sales join

Nina has the overall invoice total. Join sales lines to the music catalog, prove the join preserves the sales, and report the leading genres.

```python
%pip install -q pandas matplotlib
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

## Work at the invoice line grain

Find Sweden's highest-numbered invoice. Check that the first query returns a single invoice ID.

```python
display(query("""
SELECT MAX(InvoiceId) AS invoice_id
FROM invoices
WHERE BillingCountry = 'Sweden'
"""))
```

Put that query inside the `WHERE` clause to select the invoice's item lines.

```python
display(query("""
SELECT i.InvoiceId, i.Total AS invoice_total, l.InvoiceLineId,
       l.UnitPrice, l.Quantity, l.UnitPrice * l.Quantity AS line_revenue
FROM invoices AS i
JOIN invoice_items AS l ON l.InvoiceId = i.InvoiceId
WHERE i.InvoiceId = (
    SELECT MAX(InvoiceId)
    FROM invoices
    WHERE BillingCountry = 'Sweden'
)
ORDER BY i.InvoiceId, l.InvoiceLineId
"""))
```

Invoice 326 has nine lines. Every row repeats the $8.91 order total. Sum the line revenue to recover $8.91. Change Sweden to Ireland in both queries. Predict the grain before running them. Invoice 401 gives four lines that total $3.96.

To compare both invoices, group the inner query by `BillingCountry`. Predict the two IDs it will return. Use `IN` in the outer query to keep lines for either ID. Group those lines by `InvoiceId` to get one check row per invoice.

```python
invoice_check = query("""
SELECT InvoiceId, COUNT(*) AS lines, ROUND(SUM(UnitPrice * Quantity), 2) AS revenue
FROM invoice_items
WHERE InvoiceId IN (
    SELECT MAX(InvoiceId)
    FROM invoices
    WHERE BillingCountry IN ('Sweden', 'Ireland')
    GROUP BY BillingCountry
)
GROUP BY InvoiceId
ORDER BY InvoiceId
""")
display(invoice_check)
assert list(invoice_check.itertuples(index=False, name=None)) == [(326, 9, 8.91), (401, 4, 3.96)]
```

## Check the full sales join

Predict which counts should change when the audit moves from invoices to lines. `joined_sales` holds the `FROM` and `JOIN` clauses so the audit and genre report use the same matches.

```python
joined_sales = """
FROM invoice_items AS l
JOIN invoices AS i ON i.InvoiceId = l.InvoiceId
JOIN tracks AS t ON t.TrackId = l.TrackId
JOIN genres AS g ON g.GenreId = t.GenreId
"""

audit = query("""
SELECT 'Invoices' AS stage, COUNT(*) AS rows,
       COUNT(DISTINCT InvoiceId) AS unique_ids, ROUND(SUM(Total), 2) AS revenue
FROM invoices
UNION ALL
SELECT 'Sale lines', COUNT(*), COUNT(DISTINCT InvoiceLineId),
       ROUND(SUM(UnitPrice * Quantity), 2)
FROM invoice_items
UNION ALL
SELECT 'Joined sale lines', COUNT(*), COUNT(DISTINCT l.InvoiceLineId),
       ROUND(SUM(l.UnitPrice * l.Quantity), 2)
""" + joined_sales)
display(audit)
assert audit["rows"].tolist() == [412, 2240, 2240]
assert audit["rows"].equals(audit["unique_ids"])
assert audit["revenue"].tolist() == [2328.60] * 3
```

The expected grain change produces 2,240 lines from 412 invoices. The catalog join should preserve all 2,240 unique lines and the $2,328.60. Investigate any mismatch before grouping by genre.

```python
import matplotlib.pyplot as plt

genres = query("""
SELECT g.Name AS genre, ROUND(SUM(l.UnitPrice * l.Quantity), 2) AS revenue
""" + joined_sales + """
GROUP BY g.Name
ORDER BY revenue DESC, genre
""")
display(genres.head(6))
ax = genres.head(6).sort_values("revenue").plot.barh(x="genre", y="revenue", legend=False)
ax.set(xlabel="Revenue ($)", ylabel="", title="Six highest-revenue genres")
plt.tight_layout()
plt.show()
```

Rock leads across the full archive, followed by Latin and Metal in the overall result. Give Nina the top three and explain why the audit used line revenue. She now wants to know if the same order holds within a market.
