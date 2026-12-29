# Week 05. Sneaker inspection queue

Maya needs a sneaker inspection queue with room for 135 validation images. Follow the assignment handout. The test images have no labels in the notebook.

```python
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from helpers import load_split

output = Path("output")
output.mkdir(exist_ok=True)
train_ids, X_train, y_train = load_split("train")
validation_ids, X_validation, y_validation = load_split("validation")
test_ids, X_test, _ = load_split("test")
cutoffs = [0.25, 0.50, 0.75, 0.90, 1.01]

fig, axes = plt.subplots(1, 2)
for label, ax in enumerate(axes):
    first = np.flatnonzero(y_train == label)[0]
    ax.imshow(X_train[first].reshape(28, 28), cmap="gray")
    ax.set_title(["sandal", "sneaker"][label])
    ax.axis("off")
plt.show()
```

## Part 1. Baseline and candidates

```python
# TODO: Fit the dummy classifier and both candidates on training rows.
# TODO: Save the dummy's validation accuracy to baseline.json.
```

## Part 2. Choose the rule on validation

```python
# TODO: Collect the two candidates' validation probabilities in validation_scores.csv.
# TODO: Compare the listed cutoffs under the 135-flag limit.
# TODO: Save the model and cutoff from the best eligible rule to selection.json.
# TODO: Save the selected validation confusion matrix as counts and a PNG. Inspect a misroute.
# TODO: Save that row's item ID and labels to validation_error.csv.
```

## Part 3. Score the holdout

```python
# TODO: Apply the selected fitted model and cutoff to the test examples.
# TODO: Save the three required columns to test_predictions.csv.
# TODO: Print validation and test queue lengths.
```

In this cell, explain why the next batch can have a different queue length.

## Check your saved artifacts

```python
from check_assignment import run_checks

result = run_checks()
```
