---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Do frozen features help?

Run all cells in Colab. For local use, install the packages in the first cell
into the notebook kernel's environment and run the same notebook.

```python
%pip install -q scikit-learn==1.6.1 matplotlib==3.10.1 numpy==2.2.6 scipy==1.15.3
```

Maya needs a model that can distinguish 5 from 9 on handwritten catalog
cards. Compare a pixel baseline with a head fitted on frozen features. The
source classifier learns digits 0 through 4. Both target classifiers see the
same training examples from the scikit-learn digits dataset.

```python

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

digits = load_digits()
target_ids = np.flatnonzero(np.isin(digits.target, [5, 9]))
development, test = train_test_split(
    target_ids, test_size=0.20, stratify=digits.target[target_ids], random_state=42,
)
train, validation = train_test_split(
    development, test_size=0.25, stratify=digits.target[development], random_state=42,
)
source_ids = np.flatnonzero(digits.target <= 4)
assert not np.intersect1d(source_ids, target_ids).size
pixels = digits.data / 16.0

encoder = MLPClassifier(
    hidden_layer_sizes=(32,), solver="lbfgs", max_iter=500, random_state=42,
)
encoder.fit(pixels[source_ids], digits.target[source_ids])
weights, bias = encoder.coefs_[0], encoder.intercepts_[0]

def feature_rows(ids, representation):
    rows = pixels[ids]
    if representation == "features":
        return np.maximum(0, rows @ weights + bias)
    return rows

heads = {}
validation_accuracy = {}
for name in ("pixels", "features"):
    head = LogisticRegression(max_iter=500).fit(feature_rows(train, name), digits.target[train])
    heads[name] = head
    validation_accuracy[name] = head.score(feature_rows(validation, name), digits.target[validation])
    print(f"{name}: validation accuracy {validation_accuracy[name]:.3f}")
```

Compare the validation confusion matrices. Which representation would
you take forward, and which digit would you inspect first? This notebook
leaves the test examples unseen by either head.

```python
fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
for ax, (name, head) in zip(axes, heads.items()):
    predicted = head.predict(feature_rows(validation, name))
    matrix = confusion_matrix(digits.target[validation], predicted, labels=[5, 9])
    ConfusionMatrixDisplay(matrix, display_labels=[5, 9]).plot(ax=ax, colorbar=False)
    ax.set_title(name)
    assert matrix.sum() == len(validation)
plt.show()
```
