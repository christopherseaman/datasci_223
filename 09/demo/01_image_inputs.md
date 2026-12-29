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

# Which changes preserve a digit?

Run all cells in Colab. For local use, install the packages in the first cell
into the notebook kernel's environment and run the same notebook.

```python
%pip install -q scikit-learn==1.6.1 matplotlib==3.10.1 numpy==2.2.6 scipy==1.15.3
```

Maya Chen, an archive digitization lead, wants to know which image changes
a classifier should tolerate. The scikit-learn digits collection provides real
handwritten digit images. Compare a rescale, a small translation, and a 180°
rotation. Decide which is appropriate for every image and which could change
what a reader sees.

```python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

digits = load_digits()
image = digits.images[np.flatnonzero(digits.target == 6)[0]]
normalized = image / 16.0
shifted = np.zeros_like(normalized)
shifted[:, 1:] = normalized[:, :-1]

fig, axes = plt.subplots(1, 4, figsize=(8, 2.4))
for ax, panel, title, vmax in zip(
    axes,
    [image, normalized, shifted, np.rot90(normalized, 2)],
    ["Stored pixels", "Rescaled", "Shifted", "Rotated"],
    [16, 1, 1, 1],
):
    ax.imshow(panel, cmap="gray", vmin=0, vmax=vmax)
    ax.set_title(title)
    ax.axis("off")
plt.show()
print("Stored range:", image.min(), image.max(), "normalized range:", normalized.min(), normalized.max())
```

Rescaling preserves contrast under the corresponding display limits.
A shift can crop ink and a rotated 6 can resemble a 9. Use deterministic
scaling for evaluation. Create an example-level holdout for digits 5 and 9.
The release supplies no writer IDs.

```python
target_ids = np.flatnonzero(np.isin(digits.target, [5, 9]))
development, test = train_test_split(
    target_ids, test_size=0.20, stratify=digits.target[target_ids], random_state=42,
)
train, validation = train_test_split(
    development, test_size=0.25, stratify=digits.target[development], random_state=42,
)

splits = {"train": train, "validation": validation, "test": test}
assert len(set(np.concatenate(list(splits.values())))) == len(target_ids)
for name, ids in splits.items():
    labels, counts = np.unique(digits.target[ids], return_counts=True)
    print(name, dict(zip(labels.tolist(), counts.tolist())))
batch = digits.images[train[:8]] / 16.0
print("CNN batch:", batch[:, None, :, :].shape)
print("Dense model rows:", batch.reshape(len(batch), -1).shape)
assert batch.shape == (8, 8, 8)
```
