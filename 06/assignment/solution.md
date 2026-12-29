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

# Neural networks: Compare image classifiers

Run in the assignment folder after installing the requirements. Both classifiers use the same split of 8×8 handwritten digits.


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

import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay

from helpers import OUTPUT, fit_classifier, load_data, plot_errors, plot_validation, write_results

images, labels, train_indices, val_indices, test_indices = load_data()
print("Train / validation / test:", len(train_indices), len(val_indices), len(test_indices))
```


## Part 1. Train a Dense baseline

Use Flatten, a hidden ReLU layer, and ten softmax outputs. Inspect the parameter count before fitting. Keep the epoch chosen by validation loss.


```python
dense = keras.Sequential([
    keras.Input(shape=(8, 8, 1)),
    layers.Flatten(),
    layers.Dense(48, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(10, activation="softmax"),
], name="Dense")
dense.summary()
```



```python
dense_history = fit_classifier(dense, images, labels, train_indices, val_indices)
print("Dense selected epoch (zero-based):", np.argmin(dense_history["val_loss"]))
```


## Part 2. Train a CNN

Use a convolution and pooling before the classifier head. Read the shared validation-loss figure before opening the test set.


```python
cnn = keras.Sequential([
    keras.Input(shape=(8, 8, 1)),
    layers.Conv2D(12, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.Flatten(),
    layers.Dense(10, activation="softmax"),
], name="CNN")
cnn.summary()
```



```python
cnn_history = fit_classifier(cnn, images, labels, train_indices, val_indices)
plot_validation(dense_history, cnn_history)
print("CNN selected epoch (zero-based):", np.argmin(cnn_history["val_loss"]))
```


After both epoch choices are frozen, predict both class labels on the same test images.


```python
dense_labels = dense(images[test_indices], training=False).numpy().argmax(axis=1)
cnn_labels = cnn(images[test_indices], training=False).numpy().argmax(axis=1)
```



```python
truth = labels[test_indices]
dense_summary = write_results("dense", truth, dense_labels)
cnn_summary = write_results("cnn", truth, cnn_labels)
print("Dense:", dense_summary["accuracy"], "| CNN:", cnn_summary["accuracy"])
for name, predicted in [("Dense", dense_labels), ("CNN", cnn_labels)]:
    ConfusionMatrixDisplay.from_predictions(truth, predicted, labels=np.arange(10), cmap="Blues")
    plt.title(name)
    plt.show()
```


## Part 3. Inspect held-out errors

Export both predictions with test indices and true labels. Choose one directed confusion and compare its count for each model.


```python
predictions = pd.DataFrame({
    "test_index": test_indices,
    "true_label": truth,
    "dense_label": dense_labels,
    "cnn_label": cnn_labels,
})
predictions.to_csv(OUTPUT / "held_out_predictions.csv", index=False)
display(predictions.head())

true_label, wrong_label = 8, 1
plot_errors(images, predictions, true_label, wrong_label)
counts = {
    name: int(((truth == true_label) & (predicted == wrong_label)).sum())
    for name, predicted in [("Dense", dense_labels), ("CNN", cnn_labels)]
}
print(f"Truth {true_label} predicted as {wrong_label}: {counts}")
```


The CPU example uses 8s predicted as 1s. Read the grid before writing the description. Computing the counts from the regenerated table keeps the note and the CSV in agreement.

```python
observation = (
    "Several 8s predicted as 1s have a bright upright stroke and faint loop boundaries. "
    "Both models make this error on the held-out images."
)
(OUTPUT / "error_notes.md").write_text(
    f"{true_label},{wrong_label},{counts['Dense']},{counts['CNN']}\n{observation}\n",
    encoding="utf-8",
)
```
