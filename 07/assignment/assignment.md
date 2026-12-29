---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
      jupytext_version: 1.17.1
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Assignment 7. The Moon Scoop case file

Mina runs the fictional teaching clinic's ice cream social. Find relevant support tickets and identify which model replies can inform her inventory review. Use the supplied responses to exercise validation without an API key. See the handout for the output contract.

```python
%pip install -q scikit-learn pytest
```

```python
import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

fixtures = json.loads(Path("tickets.json").read_text())
```

## Rank tickets

Build TF-IDF from ticket texts, transform the query with the same vectorizer, and compute cosine scores. Return up to k positive matches sorted by descending score. Break ties by ticket ID. Return an empty list when every score is zero.

```python
def rank_tickets(tickets, query, k=3):
    """Return positive matches as records of source_id and score."""
    raise NotImplementedError("TODO: implement rank_tickets")
```

## Check model replies

Parse each raw response. Require the three documented keys and match the source ID. Accept null item and quote as an abstention. For a named item, compare the quote with the evidence template “The [item] is missing.” Then match it to a whole sentence in the note, using periods as separators. A clean JSON response that disagrees with the evidence becomes a review. Keep one outcome per source.

```python
def review_reply(ticket, raw):
    """Return source_id, status, item, and quote."""
    raise NotImplementedError("TODO: implement review_reply")
```

```python
def response_for(ticket):
    response = fixtures["responses"][ticket["id"]]
    return json.dumps(response) if isinstance(response, dict) else response

report = {
    "search": {
        query["id"]: rank_tickets(fixtures["tickets"], query["text"])
        for query in fixtures["queries"]
    },
    "review": [
        review_reply(ticket, response_for(ticket))
        for ticket in fixtures["tickets"]
    ],
}
output = Path("output")
output.mkdir(exist_ok=True)
(output / "case_file.json").write_text(json.dumps(report, indent=2) + "\n")
for item in report["review"]:
    print(item["source_id"], item["status"], item["item"])
```

## Look at the case file

Which ticket does Mina read first for the freezer key? Why does the valid JSON for M04 still require review? Compare M03's abstention with M06's unreadable response. Add your answers to your submission.

For an optional experiment, run Demo 1 with two temperatures and compare distinct names and source duplicates. The graded case file needs no model training.

```python
from check_assignment import run_checks

result = run_checks()
```
