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

# Demo 3. Find the passage that supports the answer

Iris asks where a photograph was hidden. Rank passages, then read the source. Report missing evidence when the question has no matching terms.

Arthur Conan Doyle's complete public-domain story *A Scandal in Bohemia*, from [Project Gutenberg ebook 1661](https://www.gutenberg.org/ebooks/1661). The setup checks that the local or pinned mirror text matches the class edition.

```python
%pip install -q matplotlib scikit-learn
```

```python
import hashlib
from pathlib import Path
from urllib.request import urlopen

local_source = Path("source/scandal_in_bohemia.txt")
if not local_source.is_file():
    local_source = Path("04/demo") / local_source
if local_source.is_file():
    story = local_source.read_text(encoding="utf-8")
else:
    commit = "b9067c2a9a5b56bc56ba1ababe30dc8322ba6e73"
    url = f"https://raw.githubusercontent.com/RajRudra06/FGAI-Assignment-IA2/{commit}/data/sherlock_raw.txt"
    with urlopen(url, timeout=30) as response:
        book = response.read().decode("utf-8-sig")
    chapter = book.split("\nI. A SCANDAL IN BOHEMIA\n", 1)[1]
    story = chapter.split("\nII. THE RED-HEADED LEAGUE\n", 1)[0].strip() + "\n"

expected_hash = "3d2ff9143461f6be93a48efcc0ab1fb51072e660ecbc10500256047c2f1e216f"
assert hashlib.sha256(story.encode()).hexdigest() == expected_hash
paragraphs = story.strip().split("\n\n")
print(f"{len(story.split()):,} words across {len(paragraphs)} paragraphs")
```

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

passages = {
    f"S{i // 6 + 1:02}": " ".join(" ".join(p.split()) for p in paragraphs[i:i + 6])
    for i in range(0, len(paragraphs), 6)
}
source_ids = list(passages)
query = "photograph hidden recess panel"

scores_by_method = {}
for vectorizer in (CountVectorizer(), TfidfVectorizer()):
    matrix = vectorizer.fit_transform(passages.values())
    vector = vectorizer.transform([query])
    scores_by_method[type(vectorizer).__name__] = cosine_similarity(vector, matrix)[0]

fig, axes = plt.subplots(1, 2, figsize=(9, 3), sharey=True)
for ax, (method, scores) in zip(axes, scores_by_method.items()):
    top = np.argsort(-scores, kind="stable")[:5]
    ax.bar([source_ids[i] for i in top], scores[top])
    ax.set(title=method, ylabel="Cosine similarity")
plt.show()
```

Compare the ranked IDs. Bag of words uses the frequency counts. TF-IDF changes the relative weights, so a passage's score can move even though its words stay the same.

```python
vectorizer = TfidfVectorizer()
archive_vectors = vectorizer.fit_transform(passages.values())

def search(query):
    query_vector = vectorizer.transform([query])
    if not query_vector.nnz:
        return []
    scores = cosine_similarity(query_vector, archive_vectors)[0]
    positions = sorted(range(len(source_ids)), key=lambda i: (-scores[i], source_ids[i]))
    return [(source_ids[i], float(scores[i])) for i in positions[:3] if scores[i] > 0]

hits = search(query)
assert search("defibrillator photovoltaic") == []
for source_id, score in hits:
    print(f"\n{source_id} | {score:.3f}\n{passages[source_id]}")

top_ids = [source_id for source_id, _ in hits]
terms = [word for word in query.split() if word in vectorizer.vocabulary_]
indices = [source_ids.index(source_id) for source_id in top_ids]
term_indices = [vectorizer.vocabulary_[word] for word in terms]
fig, ax = plt.subplots(figsize=(7, 2.5))
image = ax.imshow(archive_vectors[indices][:, term_indices].toarray(), aspect="auto")
ax.set(xticks=range(len(terms)), xticklabels=terms,
       yticks=range(len(top_ids)), yticklabels=top_ids)
fig.colorbar(image, ax=ax, label="TF-IDF weight")
plt.show()
```

The heatmap shows which query words contributed to each candidate. Select the passage that explicitly gives the hiding place. Record its ID and a verbatim sentence. Explain why that quote carries more evidence than the score. Week 07 will compare this lexical baseline with learned retrieval.
