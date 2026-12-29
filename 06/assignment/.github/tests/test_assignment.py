"""Check the saved reports against the published test split."""
import csv
import json
import math
from pathlib import Path

from PIL import Image, ImageChops
import pytest
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

OUTPUT = Path(__file__).resolve().parents[2] / "output"
LABELS = range(10)


@pytest.fixture(scope="module")
def predictions():
    path = OUTPUT / "held_out_predictions.csv"
    assert path.is_file(), "Save output/held_out_predictions.csv after both models are frozen."
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"test_index", "true_label", "dense_label", "cnn_label"}
        columns = reader.fieldnames or []
        assert all(columns.count(name) == 1 for name in required), (
            f"The CSV needs exactly one of each of these columns: {sorted(required)}."
        )
        try:
            rows = [{key: int(row[key]) for key in required} for row in reader]
        except (TypeError, ValueError):
            pytest.fail("Each index and label must be an integer.")

    _, truth = load_digits(return_X_y=True)
    _, expected_indices = train_test_split(
        range(len(truth)), test_size=0.20, random_state=42, stratify=truth,
    )
    indices = {row["test_index"] for row in rows}
    assert len(indices) == len(rows), "Save one row per test image. Duplicate indices were found."
    assert indices == set(expected_indices), "Export the same 360 held-out test indices from the supplied split."
    assert all(row["true_label"] == truth[row["test_index"]] for row in rows), (
        "A true label disagrees with the digit at its test index."
    )
    assert all(row[key] in LABELS for row in rows for key in ("dense_label", "cnn_label")), (
        "Both prediction columns must use labels 0 through 9."
    )
    return rows


def test_held_out_predictions(predictions):
    assert predictions


@pytest.mark.parametrize("name", ["dense", "cnn"])
def test_model_results(name, predictions):
    path = OUTPUT / f"{name}_results.json"
    assert path.is_file(), f"Save {path.name} after evaluating the {name} model on the held-out rows."
    record = json.loads(path.read_text(encoding="utf-8"))
    truth = [row["true_label"] for row in predictions]
    predicted = [row[f"{name}_label"] for row in predictions]
    expected = confusion_matrix(truth, predicted, labels=list(LABELS)).tolist()
    assert record.get("confusion_matrix") == expected, (
        f"{name}: the matrix must count the same true/predicted pairs as the CSV, in digit order 0–9."
    )
    accuracy = record.get("accuracy")
    assert type(accuracy) in (float, int) and 0 <= accuracy <= 1 and math.isclose(
        accuracy, sum(expected[i][i] for i in LABELS) / len(truth), abs_tol=0.0005,
    ), f"{name}: accuracy must agree with the diagonal sum divided by 360."
    assert accuracy >= 0.5, (
        f"{name}: accuracy was {accuracy:.1%}. A fitted digit classifier should correctly classify "
        "at least half of the test images. Check model fitting and prediction axes."
    )


@pytest.mark.parametrize("name", ["validation_loss.png", "confused_pair.png"])
def test_readable_figure(name):
    path = OUTPUT / name
    assert path.is_file(), f"Save output/{name} after plotting."
    try:
        with Image.open(path) as image:
            assert image.format == "PNG", f"{name} is not a PNG file."
            rgb = image.convert("RGB")
    except OSError:
        pytest.fail(f"{name} could not be opened. Re-export it with Matplotlib.")
    background = Image.new("RGB", rgb.size, rgb.getpixel((0, 0)))
    assert ImageChops.difference(rgb, background).getbbox(), f"{name} contains one solid color."


def test_error_notes(predictions):
    path = OUTPUT / "error_notes.md"
    assert path.is_file(), "Save the class pair and a short interpretation in output/error_notes.md."
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    assert lines, "Start error_notes.md with the four integers described in the handout."
    heading, *body = lines
    fields = heading.split(",")
    try:
        truth, wrong, dense_count, cnn_count = map(int, fields)
    except ValueError:
        pytest.fail("Write the first line as true_label,wrong_label,dense_count,cnn_count using four integers.")
    assert truth in LABELS and wrong in LABELS and truth != wrong, "Choose one off-diagonal class pair."
    expected = [
        sum(row["true_label"] == truth and row[f"{name}_label"] == wrong for row in predictions)
        for name in ("dense", "cnn")
    ]
    assert [dense_count, cnn_count] == expected and sum(expected) > 0, (
        f"For truth {truth} predicted as {wrong}, the CSV shows Dense {expected[0]}, CNN {expected[1]}."
    )
    assert any(line.strip() for line in body), "Describe a visible detail in the examples below the counts."
