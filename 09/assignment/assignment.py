import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt


THRESHOLDS = (0.50, 0.85, 0.95)


def frozen_features(pixels, encoder):
    """Return the fixed hidden activation for each pixel row."""
    raise NotImplementedError("TODO 1: apply the fitted encoder's first layer and ReLU")


def select_policy(validation):
    """Return the representation name and threshold chosen on validation.

    Each mapping value contains truth, predictions, and scores for one head.
    """
    raise NotImplementedError("TODO 2: compare validation accuracy and apply the review budget")


def decide(truth, predictions, scores, threshold):
    """Return accepted flags and counts keyed by accepted, reviewed, and accepted_errors."""
    raise NotImplementedError("TODO 3: count accepted examples, reviewed examples, and accepted errors")


def score(head, rows):
    probabilities = head.predict_proba(rows)
    return head.classes_[probabilities.argmax(axis=1)], probabilities.max(axis=1)


def main():
    digits = load_digits()
    pixels = digits.data / 16.0
    target = np.flatnonzero(np.isin(digits.target, [3, 8]))
    source = np.flatnonzero(np.isin(digits.target, [0, 1, 2, 4, 6, 7]))
    development, test = train_test_split(
        target, test_size=0.20, stratify=digits.target[target], random_state=42,
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=digits.target[development], random_state=42,
    )
    encoder = MLPClassifier(
        hidden_layer_sizes=(32,), solver="lbfgs", max_iter=500, random_state=42,
    ).fit(pixels[source], digits.target[source])

    train_rows = {"pixels": pixels[train], "features": frozen_features(pixels[train], encoder)}
    validation_rows = {
        "pixels": pixels[validation], "features": frozen_features(pixels[validation], encoder),
    }
    heads = {
        name: LogisticRegression().fit(rows, digits.target[train])
        for name, rows in train_rows.items()
    }
    validation_scores = {
        name: (digits.target[validation], *score(head, validation_rows[name]))
        for name, head in heads.items()
    }
    representation, threshold = select_policy(validation_scores)
    test_rows = pixels[test]
    if representation == "features":
        test_rows = frozen_features(test_rows, encoder)
    test_predictions, test_scores = score(heads[representation], test_rows)
    val_truth, val_predictions, val_scores = validation_scores[representation]
    val_accepted, _ = decide(val_truth, val_predictions, val_scores, threshold)
    test_accepted, test_counts = decide(digits.target[test], test_predictions, test_scores, threshold)

    output = Path("output")
    output.mkdir(exist_ok=True)
    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", "split", "truth", "prediction", "score", "accepted"])
        for name, ids, predictions, scores, accepted in (
            ("validation", validation, val_predictions, val_scores, val_accepted),
            ("test", test, test_predictions, test_scores, test_accepted),
        ):
            for index, prediction, value, keep in zip(ids, predictions, scores, accepted, strict=True):
                writer.writerow([index, name, digits.target[index], prediction, value, int(keep)])
    summary = {
        "validation_accuracy": {
            name: float(np.mean(truth == predictions))
            for name, (truth, predictions, _) in validation_scores.items()
        },
        "representation": representation,
        "threshold": threshold,
        "test": {name: int(count) for name, count in test_counts.items()},
    }
    (output / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    errors = test_counts["accepted_errors"]
    fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
    ax.bar(["Correctly accepted", "Accepted errors", "Reviewed"],
           [test_counts["accepted"] - errors, errors, test_counts["reviewed"]])
    ax.set_ylabel("Test examples")
    fig.savefig(output / "review.png")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
