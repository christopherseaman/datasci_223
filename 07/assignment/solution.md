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
    vectorizer = TfidfVectorizer()
    documents = vectorizer.fit_transform([ticket["text"] for ticket in tickets])
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, documents)[0]
    hits = [
        {"source_id": ticket["id"], "score": float(score)}
        for ticket, score in zip(tickets, scores)
        if score > 0
    ]
    hits.sort(key=lambda hit: (-hit["score"], hit["source_id"]))
    return hits[:k]
```

## Check model replies

Parse each raw response. Require the three documented keys and match the source ID. Accept null item and quote as an abstention. For a named item, compare the quote with the evidence template “The [item] is missing.” Then match it to a whole sentence in the note, using periods as separators. A clean JSON response that disagrees with the evidence becomes a review. Keep one outcome per source.

```python
def review_reply(ticket, raw):
    """Return source_id, status, item, and quote."""
    result = {"source_id": ticket["id"], "status": "review", "item": None, "quote": None}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return result
    if not isinstance(parsed, dict) or set(parsed) != {"source_id", "item", "quote"}:
        return result
    if parsed["source_id"] != ticket["id"]:
        return result
    item, quote = parsed["item"], parsed["quote"]
    if item is None and quote is None:
        return {**result, "status": "abstain"}
    if not isinstance(item, str) or not item.strip() or not isinstance(quote, str):
        return result
    sentences = [part.strip() for part in ticket["text"].split(".")[:-1]]
    if quote != f"The {item} is missing." or quote[:-1] not in sentences:
        return result
    return {**result, "status": "accepted", "item": item, "quote": quote}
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

- M05 ranks first for the freezer key. Its note names the spare freezer key.
- M04 names a blue topping lid, but the quote identifies an orange topping jar.
- M03 parses and uses nulls for the unnamed item and its evidence. M06 fails JSON parsing.

For an optional experiment, run Demo 1 with two temperatures and compare distinct names and source duplicates. The graded case file needs no model training.

```python
from check_assignment import run_checks

result = run_checks()
```
