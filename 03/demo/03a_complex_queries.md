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

# Demo 3. Compare market leaders

Nina can choose a different feature genre for each country. Compare Sweden, Ireland, and Argentina. Keep ties visible and use the same definition of revenue as Demo 2.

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

## Group before ranking

The first query returns one row per market and genre. Read the first five rows for Argentina before ranking. Which rows should qualify if Nina asks for every genre with the highest revenue?

```python
market_genre_sales = """
SELECT i.BillingCountry AS market, g.Name AS genre,
       ROUND(SUM(l.UnitPrice * l.Quantity), 2) AS revenue
FROM invoice_items AS l
JOIN invoices AS i ON i.InvoiceId = l.InvoiceId
JOIN tracks AS t ON t.TrackId = l.TrackId
JOIN genres AS g ON g.GenreId = t.GenreId
WHERE i.BillingCountry IN ('Argentina', 'Ireland', 'Sweden')
GROUP BY i.BillingCountry, g.Name
"""
display(query(market_genre_sales + "ORDER BY market, revenue DESC, genre LIMIT 5"))
```

## Rank the totals within each market

Use the same grouped query as the first CTE. The second CTE computes both ranks on those rows. The outer query keeps the two highest revenue ranks per market so Nina can see the leaders and the next revenue level.

```python
ranked_query = f"""
WITH market_genre_sales AS ({market_genre_sales}),
ranked AS (
    SELECT market, genre, revenue,
           DENSE_RANK() OVER (PARTITION BY market ORDER BY revenue DESC) AS revenue_rank,
           ROW_NUMBER() OVER (PARTITION BY market ORDER BY revenue DESC, genre) AS list_order
    FROM market_genre_sales
)
SELECT market, genre, revenue, revenue_rank, list_order
FROM ranked
WHERE revenue_rank <= 2
ORDER BY market, list_order
"""
leaders = query(ranked_query)
display(leaders)
```

Ireland puts TV Shows first and Sweden puts Latin first. Two rows share rank one in Argentina. The alphabetical tie-break assigns their list positions. Predict which Argentina row remains if you change `revenue_rank <= 2` to `list_order = 1` in a copy of the query.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(11, 3.1), sharex=True)
for ax, (market, result) in zip(axes, leaders.groupby("market")):
    ax.barh(result["genre"], result["revenue"])
    ax.invert_yaxis()
    ax.set(title=market, xlabel="Revenue ($)")
plt.tight_layout()
plt.show()

observed = {(row.market, row.genre): row.revenue
            for row in leaders.itertuples() if row.revenue_rank == 1}
assert observed == {
    ("Argentina", "Alternative & Punk"): 8.91,
    ("Argentina", "Rock"): 8.91,
    ("Ireland", "TV Shows"): 13.93,
    ("Sweden", "Latin"): 11.88,
}
```

Send Nina the leaders and their revenues, including Argentina's tie. If an interface can display only one featured genre, identify which tie-break it uses and report the tied alternatives separately.
