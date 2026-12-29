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
# TODO: Build the Dense baseline from Demo 2.
dense = None
dense.summary()
```



```python
dense_history = fit_classifier(dense, images, labels, train_indices, val_indices)
print("Dense selected epoch (zero-based):", np.argmin(dense_history["val_loss"]))
```


## Part 2. Train a CNN

Use a convolution and pooling before the classifier head. Read the shared validation-loss figure before opening the test set.


```python
# TODO: Build a CNN from Demo 3.
cnn = None
cnn.summary()
```



```python
cnn_history = fit_classifier(cnn, images, labels, train_indices, val_indices)
plot_validation(dense_history, cnn_history)
print("CNN selected epoch (zero-based):", np.argmin(cnn_history["val_loss"]))
```


After both epoch choices are frozen, predict both class labels on the same test images.


```python
# TODO: use both frozen models to predict labels for the same test rows.
dense_labels = None
cnn_labels = None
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
# TODO: create and save the held-out table using the four columns in the handout.
# TODO: choose a true/wrong class pair, count it for both models, and call plot_errors.
```


Write `output/error_notes.md` from a code cell. Its first line contains the true label, wrong label, Dense count, and CNN count.

```python
# TODO: write the selected pair and both computed counts to output/error_notes.md.
# Add your own observation about a visible detail in the plotted examples.
```

## Check your saved artifacts

```python
from check_assignment import run_checks

result = run_checks()
```
