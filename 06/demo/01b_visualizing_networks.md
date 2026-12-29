---
jupyter:
  jupytext:
    text_representation:
      extension: .md
      format_name: markdown
      format_version: '1.3'
  kernelspec:
    display_name: Python 3 (ipykernel)
    language: python
    name: python3
---

# Draw a decision boundary

Run the cells from top to bottom. The notebook generates both datasets locally.


```python
%pip install -q 'tensorflow>=2.16,<2.22' 'scikit-learn==1.6.1' matplotlib pandas
```


Can one neuron separate two classes? Compare two synthetic datasets where the geometry gives you an answer before fitting.


```python
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")

import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras
from keras import layers

keras.utils.set_random_seed(42)
```



```python
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(42)
line = rng.uniform(-2, 2, (360, 2))
line_labels = (line[:, 0] + line[:, 1] > 0).astype(int)
moons, moon_labels = make_moons(n_samples=360, noise=0.14, random_state=42)
fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, x, y, name in zip(axes, [line, moons], [line_labels, moon_labels], ["Diagonal", "Moons"]):
    ax.scatter(*x.T, c=y, cmap="coolwarm", s=10)
    ax.set_title(name)
plt.show()
```


Checkpoint: draw a straight separator on each plot. Which class has points on both sides of any useful line?


```python
fig, axes = plt.subplots(2, 2, figsize=(8, 7))
for row, (x, y, name) in enumerate([(line, line_labels, "Diagonal"), (moons, moon_labels, "Moons")]):
    train, val = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42, stratify=y)
    gx, gy = np.meshgrid(
        np.linspace(x[:, 0].min(), x[:, 0].max(), 100),
        np.linspace(x[:, 1].min(), x[:, 1].max(), 100),
    )
    grid = np.c_[gx.ravel(), gy.ravel()].astype("float32")
    for col, hidden in enumerate([[], [layers.Dense(8, activation="relu")]]):
        model = keras.Sequential([keras.Input(shape=(2,)), *hidden, layers.Dense(1, activation="sigmoid")])
        model.compile(optimizer=keras.optimizers.Adam(0.03), loss="binary_crossentropy")
        for _ in range(150):
            model.train_on_batch(x[train], y[train])
        probability = model(grid, training=False).numpy().reshape(gx.shape)
        correct = (model(x[val], training=False).numpy().ravel() >= 0.5) == y[val]
        ax = axes[row, col]
        ax.contourf(gx, gy, probability, levels=[0, 0.5, 1], cmap="coolwarm", alpha=0.35)
        ax.scatter(*x[val].T, c=y[val], cmap="coolwarm", s=12)
        ax.set_title(f"{name}, {model.count_params()} parameters: {correct.mean():.0%}")
plt.tight_layout()
plt.show()
```


Checkpoint: compare the threshold boundaries on validation points. The hidden layer can combine several linear pieces. This example changes parameter count as well as architecture; its scores cannot isolate the effect of depth.
