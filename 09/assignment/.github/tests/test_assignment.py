import csv
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib.image as mpimg
import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


OUTPUT = Path(__file__).resolve().parents[2] / "output"


@pytest.fixture(scope="module")
def artifacts():
    with (OUTPUT / "predictions.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    summary = json.loads((OUTPUT / "results.json").read_text())
    return rows, summary


@pytest.fixture(scope="module")
def reference():
    digits = load_digits()
    labels = digits.target
    pixels = digits.data / 16.0
    target = np.flatnonzero(np.isin(labels, [3, 8]))
    development, test = train_test_split(
        target, test_size=0.20, stratify=labels[target], random_state=42,
    )
    train, validation = train_test_split(
        development, test_size=0.25, stratify=labels[development], random_state=42,
    )
    source = np.flatnonzero(np.isin(labels, [0, 1, 2, 4, 6, 7]))
    encoder = MLPClassifier(
        hidden_layer_sizes=(32,), solver="lbfgs", max_iter=500, random_state=42,
    ).fit(pixels[source], labels[source])
    activations = np.maximum(0, pixels @ encoder.coefs_[0] + encoder.intercepts_[0])
    representations = {"pixels": pixels, "features": activations}
    models = {
        name: LogisticRegression().fit(rows[train], labels[train])
        for name, rows in representations.items()
    }
    validation_accuracy = {
        name: model.score(representations[name][validation], labels[validation])
        for name, model in models.items()
    }
    chosen = max(validation_accuracy, key=validation_accuracy.get)
    model = models[chosen]
    val_rows = representations[chosen][validation]
    val_errors = model.predict(val_rows) != labels[validation]
    val_scores = model.predict_proba(val_rows).max(axis=1)
    choices = []
    for threshold in (0.50, 0.85, 0.95):
        accepted = val_scores >= threshold
        if accepted.mean() >= 0.75:
            choices.append(((accepted & val_errors).sum(), -accepted.sum(), threshold))
    _, _, threshold = min(choices)
    return labels, {"validation": validation, "test": test}, representations[chosen], model, (
        validation_accuracy, chosen, threshold,
    )


def test_frozen_policy(artifacts, reference):
    _, summary = artifacts
    _, _, _, _, (accuracy, chosen, threshold) = reference
    assert summary["validation_accuracy"] == pytest.approx(accuracy)
    assert summary["representation"] == chosen
    assert summary["threshold"] == pytest.approx(threshold)


def test_scores_and_flags_match_designated_examples(artifacts, reference):
    rows, _ = artifacts
    labels, splits, features, model, (_, _, threshold) = reference
    assert len(rows) == sum(map(len, splits.values()))
    for split, ids in splits.items():
        expected_ids = set(ids)
        by_id = {int(row["id"]): row for row in rows if row["split"] == split}
        assert set(by_id) == expected_ids
        expected_scores = model.predict_proba(features[ids]).max(axis=1)
        expected_predictions = model.predict(features[ids])
        for index, score, predict in zip(ids, expected_scores, expected_predictions, strict=True):
            row = by_id[index]
            assert int(row["truth"]) == labels[index]
            assert int(row["prediction"]) == predict
            assert float(row["score"]) == pytest.approx(score, abs=0.001)
            assert int(row["accepted"]) == int(score >= threshold)


def test_test_counts_and_review_plot(artifacts):
    rows, summary = artifacts
    test = [row for row in rows if row["split"] == "test"]
    accepted = [row for row in test if row["accepted"] == "1"]
    assert summary["test"] == {
        "accepted": len(accepted),
        "reviewed": len(test) - len(accepted),
        "accepted_errors": sum(row["truth"] != row["prediction"] for row in accepted),
    }
    plot = mpimg.imread(OUTPUT / "review.png")
    assert plot.ndim == 3 and np.ptp(plot) > 0


@pytest.fixture(scope="module")
def assignment():
    spec = importlib.util.spec_from_file_location("assignment", OUTPUT.parent / "assignment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_encoder_activations_on_unseen_rows(assignment):
    encoder = SimpleNamespace(
        coefs_=[np.array([[2.0, -1.0], [-1.0, 1.0]])],
        intercepts_=[np.array([-0.5, 0.25])],
    )
    expected = np.array([[1.5, 0.0], [0.0, 1.25], [0.5, 0.25]])
    np.testing.assert_allclose(
        assignment.frozen_features(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), encoder),
        expected,
    )


def test_policy_when_features_win_at_the_review_budget(assignment):
    truth = np.array([3, 8, 3, 8])
    validation = {
        "pixels": (truth, np.array([3, 3, 8, 8]), np.array([0.98, 0.92, 0.90, 0.96])),
        "features": (truth, np.array([3, 8, 3, 3]), np.array([0.95, 0.97, 0.99, 0.85])),
    }
    name, threshold = assignment.select_policy(validation)
    assert name == "features", "Select the head with higher validation accuracy."
    assert threshold == pytest.approx(0.95), (
        "At 0.95, exactly one example needs review. The score equal to the cutoff is accepted."
    )

    test_truth = np.array([8, 8, 3])
    test_predictions = np.array([3, 8, 3])
    test_scores = np.array([0.95, 0.949, 0.98])
    accepted, counts = assignment.decide(test_truth, test_predictions, test_scores, threshold)
    np.testing.assert_array_equal(accepted, [True, False, True])
    assert counts == {"accepted": 2, "reviewed": 1, "accepted_errors": 1}


@pytest.mark.parametrize("seventh_score", [0.90, 0.97], ids=["more-accepted", "lower-threshold"])
def test_policy_breaks_threshold_ties(assignment, seventh_score):
    truth = np.array([3, 8, 3, 8, 3, 8, 3, 8])
    feature_predictions = np.array([3, 8, 3, 8, 3, 8, 3, 3])
    feature_scores = np.array([0.97, 0.98, 0.98, 0.99, 0.97, 0.99, seventh_score, 0.75])
    validation = {
        "pixels": (truth, np.full(8, 3), np.full(8, 0.90)),
        "features": (truth, feature_predictions, feature_scores),
    }
    assert assignment.select_policy(validation) == ("features", 0.85)
