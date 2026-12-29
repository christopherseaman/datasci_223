# Demo 3. Find the boots sent to the sneaker shelf

Maya now has separate bins for sandals, sneakers and ankle boots. Very few ankle boots arrived in this teaching batch. Check whether class weighting helps with rare errors, then show Maya a misrouted image. This notebook deliberately takes fewer boots from the fixed Fashion-MNIST release. Its splits are independent of the assignment.

Run from the first cell in Colab or local Jupyter. The release URLs point to a fixed upstream commit.

```python
%pip install -q numpy==2.2.6 pandas==2.2.3 matplotlib==3.10.3 scipy==1.15.3 scikit-learn==1.6.1
```
```python
import gzip
import json
from pathlib import Path

from joblib import dump
from hashlib import sha256
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

release = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion/"
hashes = {
    "t10k-images-idx3-ubyte.gz": "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073",
    "t10k-labels-idx1-ubyte.gz": "67da17c76eaffca5446c3361aaab5c3cd6d1c2608764d35dfb1850b086bf8dd5",
}

def read_release_file(filename, header_bytes):
    with urlopen(release + filename, timeout=30) as reply:
        compressed = reply.read()
    if sha256(compressed).hexdigest() != hashes[filename]:
        raise ValueError(f"Unexpected Fashion-MNIST bytes for {filename}")
    return np.frombuffer(gzip.decompress(compressed), dtype=np.uint8, offset=header_bytes)

images = read_release_file("t10k-images-idx3-ubyte.gz", 16).reshape(-1, 28, 28)
labels = read_release_file("t10k-labels-idx1-ubyte.gz", 8)
assert len(images) == len(labels) == 10_000
```

```python
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, f1_score

rng = np.random.default_rng(55)
class_names = {5: "sandal", 7: "sneaker", 9: "ankle boot"}
ids = np.concatenate([
    rng.choice(np.flatnonzero(labels == label), size=size, replace=False)
    for label, size in [(5, 500), (7, 500), (9, 100)]
])
development, test = train_test_split(ids, test_size=0.2, stratify=labels[ids], random_state=55)
train, valid = train_test_split(
    development, test_size=0.25, stratify=labels[development], random_state=55
)
classes = list(class_names)
names = list(class_names.values())
pd.Series(labels[train]).map(class_names).value_counts().reindex(names).plot.bar(rot=0)
plt.ylabel("Training images")
plt.show()
```

## Compare class weighting on validation

Select by macro F1. If tied, keep the unweighted model. Interpret the class-specific recall shown by the matrix diagonal.

```python
X = images.reshape(-1, 784) / 255
models = {
    "plain": LogisticRegression(max_iter=500),
    "weighted": LogisticRegression(class_weight="balanced", max_iter=500),
}
results = {}
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for (name, model), ax in zip(models.items(), axes):
    model.fit(X[train], labels[train])
    predictions = model.predict(X[valid])
    results[name] = f1_score(labels[valid], predictions, average="macro")
    ConfusionMatrixDisplay.from_predictions(
        labels[valid], predictions, labels=classes, display_labels=names,
        normalize="true", colorbar=False, ax=ax
    )
    ax.set_title(f"{name}: macro F1 {results[name]:.3f}")
plt.tight_layout()
plt.show()
winner = max(results, key=results.get)
print("Frozen model:", winner)
```

## Inspect the frozen model's held-out errors

```python
frozen = models[winner]
probabilities = frozen.predict_proba(X[test])
predicted = frozen.classes_[probabilities.argmax(axis=1)]
print(classification_report(labels[test], predicted, labels=classes,
                            target_names=names, zero_division=0))
errors = np.flatnonzero((labels[test] == 9) & (predicted == 7))
print(f"Ankle boots routed to sneakers: {len(errors)}")
fig, axes = plt.subplots(1, 4, figsize=(10, 3))
for ax in axes:
    ax.axis("off")
for ax, position in zip(axes, errors):
    ax.imshow(images[test[position]], cmap="gray")
    ax.set_title(f"{class_names[labels[test[position]]]} as\n{class_names[predicted[position]]}")
plt.show()

handoff = pd.DataFrame({"item_id": test, "actual": labels[test], "prediction": predicted})
for column, label in enumerate(frozen.classes_):
    handoff[f"probability_{label}"] = probabilities[:, column]
handoff.to_csv("demo3_test_predictions.csv", index=False)
manifest = {
    "source": release, "model": winner, "selection_metric": "validation_macro_f1",
    "validation_scores": results, "train_ids": train.tolist(),
    "validation_ids": valid.tolist(), "test_ids": test.tolist(),
}
Path("demo3_split_and_selection.json").write_text(json.dumps(manifest, indent=2))
dump(frozen, "demo3_frozen_model.joblib")
display(handoff.head())
assert len(handoff) == len(test) == handoff["item_id"].nunique()
```

Checkpoint. Explain one ankle boot sent to the sneaker bin. Report ankle boot support beside recall. The artifact bundle records the frozen model, split IDs, and held-out probabilities. Week 06 uses the same evaluation contract for a neural classifier.
