---
permalink: false
eleventyExcludeFromCollections: true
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
    words = re.findall(r"[^\W\d_]+(?:[’'][^\W\d_]+)?", passage.lower())
    count = len(words)
    return {
        "word_count": count,
        "mean_word_length": sum(map(len, words)) / count if count else 0,
        "unique_fraction": len(set(words)) / count if count else 0,
    }
```

## Find written dates with context

Find occurrences of an English month name followed by a day, comma, and four-digit year, such as `October 9, 1890`. Return one record per match, in reading order, with keys `text`, `start`, and `end` and half-open offsets in the passage passed to your function.

```python
def find_dates(passage):
    months = "January|February|March|April|May|June|July|August|September|October|November|December"
    pattern = fr"\b(?:{months}) (?:[1-9]|[12]\d|3[01]), \d{{4}}\b"
    return [
        {"text": match.group(), "start": match.start(), "end": match.end()}
        for match in re.finditer(pattern, passage)
    ]
```

## Retrieve at most three passages

Fit TF-IDF on the passages. Transform the query using that same vectorizer and compare the results using cosine similarity. Return up to `k` records with `source_id` and `score`. Keep positive matches in descending score order, breaking ties by ascending source ID.

```python
def rank_passages(passages, query, k=3):
    ids = list(passages)
    vectorizer = TfidfVectorizer()
    archive = vectorizer.fit_transform(passages.values())
    vector = vectorizer.transform([query])
    scores = cosine_similarity(vector, archive)[0]
    hits = [{"source_id": source_id, "score": float(score)}
            for source_id, score in zip(ids, scores) if score > 0]
    return sorted(hits, key=lambda hit: (-hit["score"], hit["source_id"]))[:k]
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
source_id = next(
    hit["source_id"] for hit in rankings["closure"]
    if "THE RED-HEADED LEAGUE IS DISSOLVED." in passages[hit["source_id"]]
)
date = dates[source_id][0]["text"]
closure_evidence = {
    "source_id": source_id,
    "quote": f"THE RED-HEADED LEAGUE IS DISSOLVED. {date}.",
    "date": date,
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

## Interpretation

The second half has a higher mean word length (4.19 versus 4.03 characters) and a higher unique-word fraction (0.271 versus 0.254). These figures describe the two groups of passages under the specified tokenizer. The closure query ranked R16 first because it shares weighted terms with the query. The dated notice itself establishes when the League closed.

```python
from check_assignment import run_checks

result = run_checks()
```
