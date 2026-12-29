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

# Demo 2. Find the right help desk ticket

Ravi runs the training clinic's support desk. Find archived tickets that could help answer new requests. Compare the rankings before sending any text to a generator.

```python
%pip install -q matplotlib scikit-learn
```

## Give both methods the same archive

The fictional archive has 24 tickets across six topics. Build TF-IDF using the archive only. A low-rank embedding learns recurring word combinations by compressing the TF-IDF matrix. A query must still share some vocabulary with the archive.

```python
from collections import defaultdict

import matplotlib.pyplot as plt
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

topics = {
    "access": [
        "Account access denied after password reset",
        "Cannot sign in to account following password reset",
        "Locker key denied at storage desk",
        "Account password reset restored sign in",
    ],
    "label": [
        "Printer jam stopped specimen labels",
        "Tube barcode printer tracking labels failed",
        "Print label rolls stored near reception",
        "Specimen printer jam blocked tube barcode",
    ],
    "cold": [
        "Freezer temperature alarm sounded overnight",
        "Freezer logger reported warm cabinet temperature",
        "Cold room cabinet temperature monitoring alarm",
        "Freezer alarm on warm overnight cabinet",
    ],
    "scan": [
        "Damaged ticket barcode prevented inventory scan",
        "Inventory scanner failed to read torn tag",
        "Scan unreadable tag to update inventory",
        "Damaged tag prevented inventory scan",
    ],
    "schedule": [
        "Shift rota changed before the training session",
        "Volunteer schedule overlap for afternoon shift",
        "Training roster afternoon rota updated",
        "Volunteer shift schedule conflicts with roster",
    ],
    "delivery": [
        "Courier shipment delayed at loading bay",
        "Late package delivery held at dispatch",
        "Courier package shipment tracking updated",
        "Loading bay package delivery missing from dispatch",
    ],
}
archive = [(f"T{i:02d}", topic, note)
           for i, (topic, note) in enumerate(
               ((topic, note) for topic, notes in topics.items() for note in notes), 1)]
queries = [
    ("password access", {"T01", "T02", "T04"}),
    ("tracking labels jam", {"T05", "T06", "T08"}),
    ("warm logger", {"T10", "T12"}),
    ("unreadable inventory barcode", {"T13", "T14", "T15", "T16"}),
    ("rota overlap", {"T18", "T20"}),
    ("package tracking", {"T21", "T22", "T23", "T24"}),
    ("solar panel installation", set()),
    ("courier badge reader", set()),
]
assert len(archive) == 24

vectorizer = TfidfVectorizer()
lexical_docs = vectorizer.fit_transform([note for _, _, note in archive])
embedding = TruncatedSVD(n_components=6, random_state=223)
learned_docs = embedding.fit_transform(lexical_docs)
```

## Rank and inspect

The first row below shows which tickets each method would return for the same query. The reference IDs were labeled for each query before ranking. Check the ticket text to see why a candidate belongs in that set.

```python
def rank(scores):
    positive = [i for i, score in enumerate(scores) if score > 0]
    return sorted(positive, key=lambda i: (-scores[i], archive[i][0]))[:3]

hit_counts = defaultdict(int)
tracking_ranks = {}
for query, relevant in queries:
    vector = vectorizer.transform([query])
    scored = {
        "TF-IDF": cosine_similarity(vector, lexical_docs)[0],
        "Learned": cosine_similarity(embedding.transform(vector), learned_docs)[0],
    }
    print(f"\n{query} | Reference IDs: {sorted(relevant)}")
    for method, scores in scored.items():
        indices = rank(scores) if vector.nnz else []
        verified = any(archive[i][0] in relevant for i in indices)
        hit_counts[method] += int(verified)
        if query == "tracking labels jam":
            tracking_ranks[method] = [(archive[i][0], scores[i]) for i in indices]
        print(method, [(archive[i][0], round(float(scores[i]), 2), archive[i][2]) for i in indices])

plt.bar(hit_counts.keys(), hit_counts.values())
plt.ylim(0, 6)
plt.ylabel("Answerable queries with a relevant top-three hit")
plt.show()
```

The solar panel query has no matching vocabulary. The badge reader query shares “courier” with the archive and retrieves tickets about shipments. Neither query has supporting evidence. Which tickets would you send Ravi for “tracking labels jam”? Cite the words in each ticket that support your choice.

## Inspect a ranking as well as the hit count

```python
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7, 3))
for ax, (method, hits) in zip(axes, tracking_ranks.items()):
    labels, scores = zip(*hits)
    ax.bar(labels, scores)
    ax.set(title=method, ylim=(0, 1), ylabel="Cosine similarity")
plt.show()
```

Compare the ticket IDs before comparing their scores. A larger score in the learned space does not by itself establish that its top ticket is more useful. Check the ticket text printed above before selecting one to send.
