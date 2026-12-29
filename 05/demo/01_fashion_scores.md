# Demo 1. Which bin gets the boot?

Maya runs a clothing donation sorter. She wants a first estimate of how often an ankle boot goes into the sandal bin. Use one image per row from the published Fashion-MNIST test file as a classroom dataset. This notebook makes its own split and leaves a holdout closed.

On Colab or in a local Jupyter notebook, run from the first cell. The release URLs point to a fixed upstream commit.

```python
%pip install -q numpy==2.2.6 pandas==2.2.3 matplotlib==3.10.3 scipy==1.15.3 scikit-learn==1.6.1
```
```python
import gzip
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

## Inspect the training images

```python
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay

ids = np.flatnonzero(np.isin(labels, [5, 9]))
development, test = train_test_split(ids, test_size=0.2, stratify=labels[ids], random_state=42)
train, valid = train_test_split(
    development, test_size=0.25, stratify=labels[development], random_state=42
)
assert len(set(train) & set(valid)) == len(set(development) & set(test)) == 0

names = {5: "sandal", 9: "ankle boot"}
sample = [train[labels[train] == label][0] for label in names]
fig, axes = plt.subplots(1, 2)
for ax, row in zip(axes, sample):
    ax.imshow(images[row], cmap="gray")
    ax.set_title(names[labels[row]])
    ax.axis("off")
plt.show()
```

## Read scores before routing items

Flatten each image to one row. Division by 255 is fixed, so the validation values never influence it.

```python
X = images.reshape(-1, 784) / 255
y = (labels == 9).astype(int)
dummy = DummyClassifier(strategy="most_frequent").fit(X[train], y[train])
model = LogisticRegression(max_iter=500, random_state=42).fit(X[train], y[train])
positive_column = list(model.classes_).index(1)
scores = model.predict_proba(X[valid])[:, positive_column]
display(pd.DataFrame({"item_id": valid, "is_boot": y[valid], "score": scores}).head())
print(f"Dummy validation accuracy: {dummy.score(X[valid], y[valid]):.1%}")
```

## Count the misroutes under two rules

```python
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, cutoff in zip(axes, [0.50, 0.75]):
    ConfusionMatrixDisplay.from_predictions(
        y[valid], scores >= cutoff, labels=[0, 1], display_labels=["sandal", "boot"],
        colorbar=False, ax=ax
    )
    ax.set_title(f"Validation cutoff {cutoff:.2f}")
plt.tight_layout()
plt.show()
```

Checkpoint. Count false negatives for each cutoff. Tell Maya which cutoff sends more boots to sandals, using the actual counts. Keep the test rows closed until the rule is chosen.
