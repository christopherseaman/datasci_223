# Demo 2. Compare two models for a review queue

Dr. Rivera is teaching a mock review of the Wisconsin Diagnostic Breast Cancer benchmark included in scikit-learn. Her team can review at most 45 of the validation cases. Use recorded features to practice ranking and count cases labeled malignant that would be missed. This is a benchmark exercise.

Run the cells from the top in Colab or local Jupyter. The pinned scikit-learn release provides the dataset.

```python
%pip install -q numpy==2.2.6 pandas==2.2.3 matplotlib==3.10.3 scipy==1.15.3 scikit-learn==1.6.1
```

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = load_breast_cancer()
X, y = data.data, (data.target == 0).astype(int)
ids = np.arange(len(y))
development, test = train_test_split(ids, test_size=0.2, stratify=y, random_state=24)
train, valid = train_test_split(
    development, test_size=0.25, stratify=y[development], random_state=24
)
display(pd.Series(y[train]).map({0: "benign", 1: "malignant"}).value_counts().rename("training cases"))
```

## Compare scores on the same cases

```python
candidates = {
    "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
    "forest": RandomForestClassifier(n_estimators=80, random_state=24),
}
validation = {}
fig, ax = plt.subplots()
for name, model in candidates.items():
    model.fit(X[train], y[train])
    scores = model.predict_proba(X[valid])[:, list(model.classes_).index(1)]
    validation[name] = scores
    RocCurveDisplay.from_predictions(y[valid], scores, name=name, ax=ax)
    print(name, f"validation AUROC {roc_auc_score(y[valid], scores):.3f}")
plt.show()
```

The ROC curve compares rankings. The queue rule must satisfy the review capacity. Try the same thresholds for each candidate. Choose most caught, then fewest flags, then logistic if tied. If the same model produces an identical queue at multiple thresholds, take the smaller listed cutoff.

```python
review = pd.DataFrame([
    {"model": name, "cutoff": cutoff, "flags": int(flags.sum()),
     "caught": int((flags & (y[valid] == 1)).sum())}
    for name, scores in validation.items()
    for cutoff in [0.25, 0.50, 0.75, 0.90, 1.01]
    for flags in [scores >= cutoff]
])
review["preference"] = review["model"].map({"logistic": 0, "forest": 1})
ranked = review[review["flags"] <= 45].sort_values(
    ["caught", "flags", "preference", "cutoff"], ascending=[False, True, True, True]
)
display(review.drop(columns="preference"))
choice = ranked.iloc[0]
print(f"Frozen choice: {choice['model']} at {choice['cutoff']:.2f}")
```

## Count held-out errors once

```python
frozen = candidates[choice["model"]]
scores = frozen.predict_proba(X[test])[:, list(frozen.classes_).index(1)]
predicted = scores >= choice["cutoff"]
ConfusionMatrixDisplay.from_predictions(y[test], predicted, labels=[0, 1])
plt.title("Held-out cases, frozen rule")
plt.show()

predictions = pd.DataFrame({"case_id": test, "actual": y[test], "score": scores,
                            "review": predicted.astype(int)})
print(f"Test flags: {predicted.sum()}; missed positives: {((y[test] == 1) & ~predicted).sum()}")
display(predictions.head())
```

Checkpoint. Give Dr. Rivera the validation rule, test review count and missed-case count. Explain why the validation capacity does not guarantee the same count in a new batch.
