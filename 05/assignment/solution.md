# Week 05. Sneaker inspection queue reference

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
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
baseline = {"accuracy": dummy.score(X_validation, y_validation)}
(output / "baseline.json").write_text(json.dumps(baseline))
models = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    "forest": RandomForestClassifier(n_estimators=80, random_state=42),
}
for model in models.values():
    model.fit(X_train, y_train)
print(f"Dummy validation accuracy: {baseline['accuracy']:.1%}")
```

## Part 2. Choose the rule on validation

```python
validation_tables = []
choices = []
for name, model in models.items():
    scores = model.predict_proba(X_validation)[:, list(model.classes_).index(1)]
    validation_tables.append(pd.DataFrame({
        "model": name, "item_id": validation_ids, "score": scores,
    }))
    for cutoff in cutoffs:
        flagged = scores >= cutoff
        choices.append({
            "model": name, "cutoff": cutoff, "flags": int(flagged.sum()),
            "caught": int((flagged & (y_validation == 1)).sum()),
        })
validation_scores = pd.concat(validation_tables, ignore_index=True)
validation_scores.to_csv(output / "validation_scores.csv", index=False)

choices = pd.DataFrame(choices)
choices["preference"] = choices["model"].map({"logistic": 0, "forest": 1})
ordered = choices.loc[choices["flags"] <= 135].sort_values(
    ["caught", "flags", "preference", "cutoff"], ascending=[False, True, True, True]
)
best = ordered.iloc[0]
selection = {"model": best["model"], "cutoff": float(best["cutoff"])}
(output / "selection.json").write_text(json.dumps(selection))
display(choices.drop(columns="preference"))
print(selection)

selected_scores = validation_scores[validation_scores["model"] == selection["model"]]
validation_flags = selected_scores["score"].to_numpy() >= selection["cutoff"]
matrix = ConfusionMatrixDisplay.from_predictions(
    y_validation, validation_flags, labels=[0, 1], display_labels=["sandal", "sneaker"]
)
matrix.ax_.set_title("Validation inspection queue")
matrix.figure_.savefig(output / "validation_confusion.png", dpi=120)
counts = pd.DataFrame([
    {"actual": actual, "prediction": prediction, "count": matrix.confusion_matrix[actual, prediction]}
    for actual in (0, 1) for prediction in (0, 1)
])
counts.to_csv(output / "validation_confusion.csv", index=False)
plt.show()

first_error = np.flatnonzero(validation_flags != y_validation)[0]
pd.DataFrame({
    "item_id": [validation_ids[first_error]], "actual": [y_validation[first_error]],
    "prediction": [int(validation_flags[first_error])],
}).to_csv(output / "validation_error.csv", index=False)
plt.imshow(X_validation[first_error].reshape(28, 28), cmap="gray")
plt.title("Validation item sent to the wrong bin")
plt.axis("off")
plt.show()
```

## Part 3. Score the holdout

```python
frozen_model = models[selection["model"]]
test_scores = frozen_model.predict_proba(X_test)[:, list(frozen_model.classes_).index(1)]
test_flags = test_scores >= selection["cutoff"]
pd.DataFrame({
    "item_id": test_ids, "score": test_scores, "prediction": test_flags.astype(int),
}).to_csv(output / "test_predictions.csv", index=False)
print(f"Validation flags: {validation_flags.sum()}")
print(f"Held-out flags: {test_flags.sum()}")
```

The review limit guides selection on validation. A different batch may have a different score distribution and queue length.
