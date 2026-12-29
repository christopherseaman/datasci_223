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

# Demo 1. Choose what the index should keep

Iris, a librarian, wants a frequency chart of the words in a Holmes story. She also wants readers to find the original passages. Compare tokenization and filtering before deciding what to count.

Arthur Conan Doyle's complete public-domain story *A Scandal in Bohemia*, from [Project Gutenberg ebook 1661](https://www.gutenberg.org/ebooks/1661). The setup checks that the local or pinned mirror text matches the class edition.

```python
%pip install -q matplotlib "spacy>=3.8,<3.9" https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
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

## Compare tokens on the same text

```python
from collections import Counter

import matplotlib.pyplot as plt
import spacy

nlp = spacy.load("en_core_web_sm", disable=["ner"])
doc = nlp(story)
print("Whitespace split:", story.split()[1:17])
print("spaCy split:", [token.text for token in doc if not token.is_space][1:17])

totals = {
    "Source words": len(story.split()),
    "spaCy word tokens": sum(token.is_alpha for token in doc),
    "After stop-word filter": sum(token.is_alpha and not token.is_stop for token in doc),
}
plt.barh(list(totals), list(totals.values()))
plt.xlabel("Count")
plt.show()
```

Word counts depend on the tokenization rule. This count of alphabetic spaCy tokens excludes numbers and punctuation, and the whitespace count includes them.

```python
negators = {"no", "not", "never", "n't", "n’t"}

def index_words(text_doc, preserve_negation):
    return [
        token.lemma_.lower()
        for token in text_doc
        if (token.is_alpha and not token.is_stop)
        or (preserve_negation and token.lower_ in negators)
    ]

example = nlp("Patient reports no fever.")
print("Default:", index_words(example, False))
print("Preserve negation:", index_words(example, True))
assert "no" in index_words(example, True)

common = Counter(index_words(doc, True)).most_common(12)
terms, frequencies = zip(*reversed(common))
plt.barh(terms, frequencies)
plt.xlabel("Count after filtering and lemmatization")
plt.show()
```

Lemmatization groups grammatical forms. The negation example shows why a frequency index and the source have different jobs. Give Iris the filtering choice and one case where she needs the original passage.
