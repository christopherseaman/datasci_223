"""Verify the inspection queue against the bundled Fashion-MNIST split."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.metrics import roc_auc_score

TESTS = Path(__file__).parent
ROOT = TESTS.parents[1]
OUTPUT = ROOT / "output"
CUTOFFS = (0.25, 0.50, 0.75, 0.90, 1.01)
MODELS = ("logistic", "forest")


def output_file(name):
    path = OUTPUT / name
    assert path.is_file(), f"Run the notebook to create output/{name}"
    return path


def labels(path):
    with np.load(path) as data:
        return pd.Series(data["labels"], index=data["ids"])


def check_scores(scores):
    assert scores.between(0, 1).all(), "Scores must be finite probabilities from 0 to 1."


@pytest.fixture
def validation_labels():
    return labels(ROOT / "fashion_data" / "validation.npz")


def test_dummy_baseline(validation_labels):
    train_labels = labels(ROOT / "fashion_data" / "train.npz")
    majority = train_labels.value_counts().sort_index().idxmax()
    expected = validation_labels.eq(majority).mean()
    actual = json.loads(output_file("baseline.json").read_text())["accuracy"]
    assert actual == pytest.approx(expected)


@pytest.fixture
def validation_scores(validation_labels):
    table = pd.read_csv(output_file("validation_scores.csv"), float_precision="round_trip")
    assert set(table.columns) == {"model", "item_id", "score"}
    assert set(table["model"]) == set(MODELS)
    assert not table.duplicated(["model", "item_id"]).any()
    check_scores(table["score"])
    scores = table.pivot(index="item_id", columns="model", values="score")
    assert set(scores.index) == set(validation_labels.index), "Use every validation ID exactly once per model."
    assert scores.notna().all().all(), "Both candidates need scores for the same validation IDs."
    return scores.reindex(validation_labels.index)


@pytest.fixture
def selected_rule():
    choice = json.loads(output_file("selection.json").read_text())
    assert choice["model"] in MODELS
    assert choice["cutoff"] in CUTOFFS
    return choice["model"], choice["cutoff"]


def test_selection_uses_validation_capacity(validation_scores, validation_labels, selected_rule):
    eligible = []
    for preference, model in enumerate(MODELS):
        for cutoff in CUTOFFS:
            flags = validation_scores[model].ge(cutoff)
            if flags.sum() <= 135:
                true_positives = (flags & validation_labels.eq(1)).sum()
                eligible.append((-true_positives, flags.sum(), preference, cutoff, model))

    _, _, _, cutoff, model = min(eligible)
    assert selected_rule == (model, cutoff), "Choose the highest validation catch count within capacity, then apply the specified tie breaks."


def test_reported_misroute(validation_scores, validation_labels, selected_rule):
    model, cutoff = selected_rule
    error = pd.read_csv(output_file("validation_error.csv"))
    assert set(error.columns) == {"item_id", "actual", "prediction"} and len(error) == 1
    row = error.iloc[0]
    assert row["item_id"] in validation_labels.index
    assert row["actual"] == validation_labels[row["item_id"]]
    prediction = int(validation_scores.loc[row["item_id"], model] >= cutoff)
    assert row["prediction"] == prediction
    assert prediction != row["actual"], "Report a case the selected validation rule actually misrouted."


def test_validation_confusion_matches_scores(validation_scores, validation_labels, selected_rule):
    model, cutoff = selected_rule
    flags = validation_scores[model].ge(cutoff)
    counts = pd.read_csv(output_file("validation_confusion.csv"))
    assert set(counts.columns) == {"actual", "prediction", "count"}
    assert len(counts) == 4
    expected = {
        (actual, prediction): (validation_labels.eq(actual) & flags.eq(prediction)).sum()
        for actual in (0, 1) for prediction in (0, 1)
    }
    observed = counts.set_index(["actual", "prediction"])["count"].to_dict()
    assert observed == expected, "Validation confusion counts must match the selected cutoff."


def test_validation_plot_is_a_png():
    with Image.open(output_file("validation_confusion.png")) as figure:
        assert figure.format == "PNG"
        channels = figure.convert("RGB").getextrema()
    assert any(low < high for low, high in channels), "The validation confusion plot is blank."


def test_holdout_predictions_match_frozen_cutoff(selected_rule):
    _, cutoff = selected_rule
    actual = labels(TESTS / "test_labels.npz")
    predictions = pd.read_csv(output_file("test_predictions.csv"), float_precision="round_trip")
    assert set(predictions.columns) == {"item_id", "score", "prediction"}
    assert predictions["item_id"].is_unique and set(predictions["item_id"]) == set(actual.index)
    check_scores(predictions["score"])
    predictions = predictions.set_index("item_id").reindex(actual.index)
    expected = predictions["score"].ge(cutoff).astype(int)
    assert predictions["prediction"].eq(expected).all(), "Apply the frozen cutoff to each held-out score."
    assert roc_auc_score(actual, predictions["score"]) > 0.5, "Held-out scores must beat random ranking."
    assert (predictions["prediction"].eq(1) & actual.eq(1)).any(), "The held-out queue should catch at least one sneaker."
