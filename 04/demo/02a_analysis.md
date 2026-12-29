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

# Demo 2. Give the catalog evidence for its entries

Iris wants to index dates and places in the story. Return candidate spans with paragraph IDs and exact offsets. Read the sentences before deciding which candidates tell her when or where an event occurred.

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

```python
import re
from collections import Counter

import matplotlib.pyplot as plt
import spacy

nlp = spacy.load("en_core_web_sm")
documents = list(nlp.pipe(paragraphs))
entities = [
    (f"P{i:03}", entity.text, entity.label_, entity.start_char, entity.end_char)
    for i, doc in enumerate(documents, 1)
    for entity in doc.ents
]
labels, counts = zip(*Counter(row[2] for row in entities).most_common(8))
plt.bar(labels, counts)
plt.xticks(rotation=30, ha="right")
plt.ylabel("Predicted mentions")
plt.tight_layout()
plt.show()

for source_id, text, label, start, end in entities:
    if label == "DATE" and "1888" in text:
        print(source_id, repr(text), label, (start, end))
```

The entity chart counts model mentions. A person mentioned ten times can contribute ten PERSON spans. The DATE row includes the text the model predicted, which may include more than the year.

```python
year_pattern = re.compile(r"\b(?:18|19)\d{2}\b")
year_mentions = [
    (f"P{i:03}", match.group(), match.span(), paragraph)
    for i, paragraph in enumerate(paragraphs, 1)
    for match in year_pattern.finditer(paragraph)
]
assert year_mentions
for source_id, year, (start, end), paragraph in year_mentions[:6]:
    assert paragraph[start:end] == year
    print(source_id, year, (start, end), paragraph[max(0, start - 45):end + 40])

matched_paragraphs = {
    "Entity DATE": len({row[0] for row in entities if row[2] == "DATE"}),
    "Regex year": len({row[0] for row in year_mentions}),
}
plt.bar(matched_paragraphs.keys(), matched_paragraphs.values())
plt.ylabel("Paragraphs with a match")
plt.show()
```

Regex finds years with the specified form. The recognizer can also find dates written in words or relative to an event. Read the contexts printed beside the years and give Iris one exact date span, its paragraph ID, and what it actually dates.
