"""Check saved digit classifier reports against the course split."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from PIL import Image
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

LABELS = range(10)


def _require(condition, detail):
    if not condition:
        raise ValueError(detail)


def _predictions(path, expected):
    columns = ("test_index", "true_label", "dense_label", "cnn_label")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        header = reader.fieldnames or []
        _require(all(header.count(column) == 1 for column in columns), f"Use one of each column: {', '.join(columns)}.")
        rows = {}
        for row in reader:
            _require(None not in row and all(row[col] is not None for col in columns), "Fill every required column.")
            index, truth, dense, cnn = (int(row[col]) for col in columns)
            _require(index not in rows, f"Test index {index} appears more than once.")
            _require(index in expected, f"Index {index} is outside the supplied held-out split.")
            _require(truth == expected[index], f"Test index {index} has true label {expected[index]}. Found {truth}.")
            _require(dense in LABELS and cnn in LABELS, f"Use labels 0 through 9 at test index {index}.")
            rows[index] = (truth, dense, cnn)
    _require(rows.keys() == expected.keys(), f"Expected {len(expected)} held-out indices. Found {len(rows)}.")
    return rows


def _model_results(path, rows, model_index):
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    _require(isinstance(result, dict), "Save a JSON object with accuracy and confusion_matrix.")
    matrix, accuracy = result.get("confusion_matrix"), result.get("accuracy")
    _require(
        isinstance(matrix, list) and len(matrix) == 10
        and all(
            isinstance(row, list) and len(row) == 10
            and all(type(count) in (float, int) and count >= 0 and count % 1 == 0 for count in row)
            for row in matrix
        ),
        "Save a 10×10 matrix of whole, nonnegative counts in digit order.",
    )
    _require(type(accuracy) in (int, float) and 0 <= accuracy <= 1, "Save accuracy as a number from 0 to 1.")
    _require(rows is not None, "Fix held_out_predictions.csv before checking the matrix and accuracy.")
    expected = [[0] * 10 for _ in LABELS]
    for row in rows.values():
        expected[row[0]][row[model_index]] += 1
    for truth in LABELS:
        for prediction in LABELS:
            count = expected[truth][prediction]
            _require(
                matrix[truth][prediction] == count,
                f"CSV counts {count} for true {truth} predicted as {prediction}. Matrix has {matrix[truth][prediction]}.",
            )
    expected_accuracy = sum(expected[digit][digit] for digit in LABELS) / len(rows)
    _require(math.isclose(accuracy, expected_accuracy, abs_tol=0.0005), f"Expected accuracy {expected_accuracy:.4f}. Found {accuracy}.")
    _require(accuracy >= 0.5, f"Expected at least 50% accuracy. Found {accuracy:.1%}. Check fitting and prediction axes.")


def _plot(path):
    with Image.open(path) as image:
        _require(image.format == "PNG", "Export the plot as a PNG.")
        rgba = image.convert("RGBA")
        visible = Image.new("RGB", rgba.size, "white")
        visible.paste(rgba, mask=rgba.getchannel("A"))
        _require(any(low < high for low, high in visible.getextrema()), "The plot is blank.")


def _error_notes(path, rows):
    lines = path.read_text(encoding="utf-8-sig").strip().splitlines()
    try:
        truth, wrong, dense_count, cnn_count = map(int, lines[0].split(","))
    except (IndexError, ValueError):
        raise ValueError("Start with four integers: true_label,wrong_label,dense_count,cnn_count.") from None
    _require(truth in LABELS and wrong in LABELS and truth != wrong, "Choose an off-diagonal class pair.")
    _require(any(line.strip() for line in lines[1:]), "Describe a visible detail below the counts.")
    _require(rows is not None, "Fix held_out_predictions.csv before checking the counts.")
    selected = [row for row in rows.values() if row[0] == truth]
    expected = tuple(sum(row[model] == wrong for row in selected) for model in (1, 2))
    _require(sum(expected) > 0, f"Neither model predicted {wrong} for true {truth}. Choose a pair with an error.")
    _require(
        (dense_count, cnn_count) == expected,
        f"True {truth} predicted as {wrong}: CSV shows Dense {expected[0]}, CNN {expected[1]}. "
        f"Notes say Dense {dense_count}, CNN {cnn_count}.",
    )


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    _, labels = load_digits(return_X_y=True)
    _, test_indices = train_test_split(range(len(labels)), test_size=0.20, random_state=42, stratify=labels)
    expected = {index: int(labels[index]) for index in test_indices}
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

    predictions = check("Held-out predictions", "held_out_predictions.csv", _predictions, expected)
    check("Dense results", "dense_results.json", _model_results, predictions, 1)
    check("CNN results", "cnn_results.json", _model_results, predictions, 2)
    check("Validation curve", "validation_loss.png", _plot)
    check("Confused pair plot", "confused_pair.png", _plot)
    check("Error notes", "error_notes.md", _error_notes, predictions)
    return results
