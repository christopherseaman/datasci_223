"""Check saved sneaker queue artifacts against the course reference split."""

from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

CUTOFFS = (0.25, 0.50, 0.75, 0.90, 1.01)
MODELS = ("logistic", "forest")
CAPACITY = 135


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _read_json(path):
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    _require(isinstance(value, dict), "Save a JSON object.")
    return value


def _read_csv(path, *columns):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        header = reader.fieldnames or []
        _require(
            len(header) == len(columns) and set(header) == set(columns),
            f"Use one column for each of {', '.join(columns)}.",
        )
        rows = list(reader)
    _require(
        all(None not in row and None not in row.values() for row in rows),
        "Each row needs a value for every column.",
    )
    return rows


def _score(raw):
    score = float(raw)
    _require(0 <= score <= 1, "Use finite probabilities from 0 to 1.")
    return score


def _baseline(path, expected):
    accuracy = _read_json(path).get("accuracy")
    _require(
        type(accuracy) in (float, int) and 0 <= accuracy <= 1
        and math.isclose(accuracy, expected, abs_tol=1e-6),
        f"Expected the majority dummy's validation accuracy of {expected:.1%}. Found {accuracy!r}.",
    )


def _validation_scores(path, truth):
    scores = {model: {} for model in MODELS}
    for row in _read_csv(path, "model", "item_id", "score"):
        model = row["model"]
        _require(model in scores, "Use logistic and forest as the two model names.")
        item_id = int(row["item_id"])
        _require(item_id not in scores[model], f"Duplicate validation item {item_id} for {model}.")
        scores[model][item_id] = _score(row["score"])
    for model in MODELS:
        ids = scores[model].keys()
        _require(
            ids == truth.keys(),
            f"{model}: expected every validation ID once. Missing {len(truth.keys() - ids)}, "
            f"unexpected {len(ids - truth.keys())}.",
        )
    return scores


def _selection(path):
    choice = _read_json(path)
    model, cutoff = choice.get("model"), choice.get("cutoff")
    _require(model in MODELS and cutoff in CUTOFFS, "Use a listed model and cutoff.")
    return model, cutoff


def _best_rule(_path, scores, choice, truth):
    _require(choice is not None and scores is not None, "Fix the selection or validation scores first.")
    eligible = []
    for preference, model in enumerate(MODELS):
        for cutoff in CUTOFFS:
            flagged = [item for item, score in scores[model].items() if score >= cutoff]
            if len(flagged) <= CAPACITY:
                eligible.append((-sum(truth[item] for item in flagged), len(flagged), preference, cutoff))
    _, _, preference, cutoff = min(eligible)
    expected = MODELS[preference], cutoff
    _require(
        choice == expected,
        f"Expected {expected[0]} at {expected[1]:.2f}. Found {choice[0]} at {choice[1]:.2f}. "
        f"Keep at most {CAPACITY} flags, then apply the catch count and tie rules.",
    )


def _flags(scores, choice):
    _require(choice is not None and scores is not None, "Fix the selection or validation scores first.")
    model, cutoff = choice
    return {item: int(score >= cutoff) for item, score in scores[model].items()}


def _misroute(path, scores, choice, truth):
    rows = _read_csv(path, "item_id", "actual", "prediction")
    _require(len(rows) == 1, "Save one validation misroute.")
    item, actual, prediction = (int(rows[0][column]) for column in ("item_id", "actual", "prediction"))
    _require(item in truth, f"{item} is outside the validation split.")
    flags = _flags(scores, choice)
    _require(
        (actual, prediction) == (truth[item], flags[item]),
        f"Validation item {item} has actual {truth[item]} and prediction {flags[item]}.",
    )
    _require(actual != prediction, f"The selected rule correctly routed item {item}. Choose a misroute.")


def _confusion(path, scores, choice, truth):
    rows = _read_csv(path, "actual", "prediction", "count")
    counts = {(int(row["actual"]), int(row["prediction"])): int(row["count"]) for row in rows}
    flags = _flags(scores, choice)
    observed = Counter((label, flags[item]) for item, label in truth.items())
    expected = {(label, flag): observed[label, flag] for label in (0, 1) for flag in (0, 1)}
    _require(
        len(rows) == 4 and counts == expected,
        f"Expected one count per actual and predicted pair: {expected}. Found {counts}.",
    )


def _plot(path):
    with Image.open(path) as image:
        _require(image.format == "PNG", "Export the plot as a PNG.")
        rgba = image.convert("RGBA")
        visible = Image.new("RGB", rgba.size, "white")
        visible.paste(rgba, mask=rgba.getchannel("A"))
        _require(any(low < high for low, high in visible.getextrema()), "The confusion plot is blank.")


def _holdout(path, choice, truth):
    scores, predictions = {}, {}
    for row in _read_csv(path, "item_id", "score", "prediction"):
        item = int(row["item_id"])
        _require(item not in scores, f"Duplicate test item {item}.")
        scores[item] = _score(row["score"])
        predictions[item] = int(row["prediction"])
    _require(
        scores.keys() == truth.keys(),
        f"Expected every test ID once. Missing {len(truth.keys() - scores.keys())}, "
        f"unexpected {len(scores.keys() - truth.keys())}.",
    )
    _require(choice is not None, "Fix the validation selection to check the frozen cutoff.")
    _, cutoff = choice
    mismatches = [item for item, score in scores.items() if predictions[item] != int(score >= cutoff)]
    _require(not mismatches, f"Apply the frozen cutoff {cutoff:.2f}. First mismatches: {mismatches[:3]}.")
    auc = roc_auc_score(list(truth.values()), [scores[item] for item in truth])
    _require(auc > 0.5, f"Expected test ROC AUC above 0.5. Found {auc:.4f}.")
    _require(any(truth[item] and predictions[item] for item in truth), "Catch at least one test sneaker.")


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    with np.load(Path(__file__).with_name("_reference_labels.npz")) as reference:
        validation = dict(zip(reference["validation_ids"].tolist(), reference["validation_labels"].tolist()))
        test = dict(zip(reference["test_ids"].tolist(), reference["test_labels"].tolist()))
        majority = reference["majority_label"].item()
    expected_baseline = sum(label == majority for label in validation.values()) / len(validation)
    output = submission_dir / "output"
    results = []

    def check(name, filename, verify, *args):
        path = output / filename
        try:
            result = verify(path, *args)
        except FileNotFoundError:
            results.append((name, f"Save output/{filename}."))
        except (ValueError, OSError, csv.Error, Image.DecompressionBombError) as error:
            results.append((name, f"output/{filename}: {error}"))
        else:
            results.append((name, None))
            return result

    check("Dummy baseline", "baseline.json", _baseline, expected_baseline)
    scores = check("Validation scores", "validation_scores.csv", _validation_scores, validation)
    choice = check("Selection format", "selection.json", _selection)
    check("Best rule within capacity", "selection.json", _best_rule, scores, choice, validation)
    check("Validation confusion counts", "validation_confusion.csv", _confusion, scores, choice, validation)
    check("Validation confusion plot", "validation_confusion.png", _plot)
    check("Validation misroute", "validation_error.csv", _misroute, scores, choice, validation)
    check("Held-out predictions", "test_predictions.csv", _holdout, choice, test)
    return results
