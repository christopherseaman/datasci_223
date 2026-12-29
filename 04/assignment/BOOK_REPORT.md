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

# The Red-Headed League. A case report for the library

Iris is preparing a reading-room exhibit. She needs style measurements, ranked passages, and the exact notice that tells readers when the League closed. Read the handout before filling in the three functions and the evidence record.

```python
import hashlib
import json
import re
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

text = Path("red_headed_league.txt").read_text(encoding="utf-8")
expected_sha256 = "528b07177203b33b8cf75f3f825a3a2bde6153cf9de419ff3117a87c761c7338"
assert hashlib.sha256(text.encode()).hexdigest() == expected_sha256
paragraphs = text.strip().split("\n\n")
passages = {
    f"R{i // 6 + 1:02}": " ".join(" ".join(p.split()) for p in paragraphs[i:i + 6])
    for i in range(0, len(paragraphs), 6)
}
queries = {
    "closure": "red headed league dissolved october",
    "work": "copy encyclopædia britannica",
    "missing": "defibrillator photovoltaic",
}
print(f"Loaded {len(passages)} passages.")
```

## Measure style

Write a function that lowercases the word tokens and returns a dictionary with `word_count`, `mean_word_length`, and `unique_fraction`. For this report, a word is a run matching `[^\W\d_]+(?:[’'][^\W\d_]+)?`. Count the internal apostrophe in the word length. Return zero for all three values on empty input.

```python
def measure_style(passage):
    raise NotImplementedError
```

## Find written dates with context

Find occurrences of an English month name followed by a day, comma, and four-digit year, such as `October 9, 1890`. Return one record per match, in reading order, with keys `text`, `start`, and `end` and half-open offsets in the passage passed to your function.

```python
def find_dates(passage):
    raise NotImplementedError
```

## Retrieve at most three passages

Fit TF-IDF on the passages. Transform the query using that same vectorizer and compare the results using cosine similarity. Return up to `k` records with `source_id` and `score`. Keep positive matches in descending score order, breaking ties by ascending source ID.

```python
def rank_passages(passages, query, k=3):
    raise NotImplementedError
```

```python
rankings = {key: rank_passages(passages, query) for key, query in queries.items()}
dates = {hit["source_id"]: find_dates(passages[hit["source_id"]]) for hit in rankings["closure"]}
for key, hits in rankings.items():
    print(key, hits)
for hit in rankings["closure"]:
    source_id = hit["source_id"]
    print(source_id, passages[source_id], dates[source_id], sep="\n")
```

## Read the closure notice

Fill in the exact passage ID and quote the announcement, including its date. Locate the date inside that passage with your date function. Explain in the final Markdown cell how the mean word length and unique-word fraction differ between the two halves, and why cosine similarity alone cannot establish the date of closure.

```python
closure_evidence = {
    "source_id": "",
    "quote": "",
    "date": "",
}
```

```python
values = list(passages.values())
midpoint = len(values) // 2
report = {
    "style": {
        "first_half": measure_style(" ".join(values[:midpoint])),
        "second_half": measure_style(" ".join(values[midpoint:])),
        "full": measure_style(" ".join(values)),
    },
    "rankings": rankings,
    "dates": dates,
    "closure_evidence": closure_evidence,
}
Path("case_report.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report["style"], indent=2))
```

## Your interpretation

Compare the two halves and explain your evidence decision here.

```python
from check_assignment import run_checks

result = run_checks()
```
