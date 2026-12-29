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

# Which digits should a human check?

Run all cells in Colab. For local use, install the packages in the first cell
into the notebook kernel's environment and run the same notebook.

```python
%pip install -q scikit-learn==1.6.1 matplotlib==3.10.1 numpy==2.2.6 scipy==1.15.3
```

Maya can review at most one quarter of the cards. Reproduce the two
models from Demo 2. Choose the higher validation accuracy, with ties going
to the simpler pixel model. Compare three thresholds on validation before
opening the test set.

```python

import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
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

Count the accepted errors and the number sent to Maya. Among choices
that fit the review budget on validation, pick the fewest accepted errors.
Break ties by accepting more. If those counts also tie, use the lower
threshold. A binary model's largest class probability is always at least 0.50,
so that threshold always meets the budget.

```python
chosen = max(heads, key=validation_accuracy.get)
head = heads[chosen]

def score_examples(ids):
    probabilities = head.predict_proba(feature_rows(ids, chosen))
    scores = probabilities.max(axis=1)
    predictions = head.classes_[probabilities.argmax(axis=1)]
    return scores, predictions

def decision_counts(scores, predictions, truth, threshold):
    accepted = scores >= threshold
    errors = predictions != truth
    return accepted.sum(), (accepted & errors).sum()

thresholds = [0.5, 0.85, 0.95]
validation_scores, validation_predictions = score_examples(validation)
counts = {
    threshold: decision_counts(validation_scores, validation_predictions, digits.target[validation], threshold)
    for threshold in thresholds
}
for threshold, (accepted, errors) in counts.items():
    print(f"{threshold:.2f}: review {len(validation)-accepted}, accepted errors {errors}")
candidates = [threshold for threshold, (accepted, _) in counts.items()
              if accepted / len(validation) >= 0.75]
threshold = min(candidates, key=lambda t: (counts[t][1], -counts[t][0], t))
print(f"Frozen policy: {chosen} at {threshold:.2f}")
```

Apply the frozen policy once. Inspect an example from the review
queue and any error that passed the threshold. A validation budget
describes the validation rows. Report the test workload even when it
exceeds that budget.

```python
scores, predictions = score_examples(test)
accepted, errors = decision_counts(scores, predictions, digits.target[test], threshold)
print(f"Test: {accepted}/{len(test)} accepted; {errors} accepted errors")
assert 0 <= errors <= accepted <= len(test)
review = test[scores < threshold]
mistakes = test[(scores >= threshold) & (predictions != digits.target[test])]
fig, axes = plt.subplots(1, 2, figsize=(5, 3))
for ax, ids, title in zip(axes, [review, mistakes], ["Review queue", "Accepted error"]):
    ax.set_title(title)
    ax.axis("off")
    if len(ids):
        ix = ids[0]
        position = np.flatnonzero(test == ix)[0]
        ax.imshow(digits.images[ix], cmap="gray")
        ax.set_title(f"{title}\n{predictions[position]} vs {digits.target[ix]}, score {scores[position]:.2f}")
    else:
        ax.text(0.5, 0.5, "No examples", ha="center", va="center")
plt.show()
```
