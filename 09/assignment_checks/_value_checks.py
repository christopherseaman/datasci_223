"""Check the Archive Review Desk artifacts without importing a submission."""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


# Digits split and both heads from the starter's seed, scikit-learn 1.6.1.
# Split, image ID, truth, then prediction and score for pixels and features.
REFERENCE_ROWS = """\
val 3 3 3 0.975973 3 0.998206
val 28 8 8 0.983160 8 0.999379
val 40 8 8 0.949851 8 0.996616
val 45 3 3 0.998760 3 0.999954
val 62 3 3 0.998311 3 0.999926
val 63 3 3 0.991085 3 0.999620
val 89 3 3 0.997320 3 0.999918
val 123 8 8 0.818195 3 0.525925
val 148 8 8 0.996206 8 0.999988
val 183 8 8 0.951554 8 0.984881
val 192 3 3 0.993216 3 0.999623
val 242 8 8 0.972011 8 0.998685
val 253 8 8 0.821179 8 0.798199
val 259 3 3 0.990651 3 0.999781
val 264 8 8 0.932174 8 0.974498
val 269 3 3 0.929625 3 0.957786
val 279 3 3 0.989816 3 0.997467
val 284 8 8 0.994823 8 0.999937
val 309 8 8 0.967082 8 0.999686
val 347 3 3 0.975997 3 0.998698
val 399 3 3 0.832589 3 0.990765
val 404 8 8 0.968005 8 0.998627
val 439 8 8 0.897422 8 0.998541
val 449 3 3 0.833172 3 0.828121
val 513 8 8 0.978923 8 0.997909
val 519 3 3 0.809366 3 0.911507
val 578 3 8 0.510619 3 0.856861
val 599 3 3 0.941370 3 0.992994
val 638 8 8 0.726737 3 0.699861
val 654 8 8 0.985073 8 0.997310
val 659 3 3 0.987827 3 0.997859
val 674 8 8 0.983746 8 0.992933
val 691 3 3 0.924967 3 0.965937
val 779 3 3 0.913395 3 0.792269
val 784 8 8 0.945275 8 0.999632
val 794 8 8 0.905192 8 0.999892
val 799 3 3 0.993546 3 0.999833
val 839 3 3 0.964389 3 0.996665
val 905 8 8 0.982256 8 0.999981
val 913 8 8 0.932619 8 0.998869
val 918 3 3 0.978551 3 0.996465
val 928 3 3 0.984380 3 0.996709
val 933 8 8 0.897906 8 0.985967
val 1015 8 8 0.908038 8 0.948958
val 1037 8 8 0.987924 8 0.999806
val 1074 3 3 0.985869 3 0.998872
val 1118 3 8 0.706795 3 0.543324
val 1141 8 8 0.975989 8 0.999751
val 1165 8 8 0.628668 8 0.798396
val 1240 3 3 0.987531 3 0.999937
val 1295 8 8 0.996426 8 0.999993
val 1310 3 3 0.968174 3 0.999287
val 1346 3 3 0.929241 3 0.998736
val 1347 3 3 0.986803 3 0.998878
val 1363 8 8 0.991729 8 0.999879
val 1385 3 3 0.987093 3 0.999159
val 1409 8 8 0.998138 8 0.999995
val 1410 8 8 0.991921 8 0.999972
val 1423 8 8 0.796679 8 0.990791
val 1443 8 8 0.668255 8 0.960206
val 1453 8 8 0.978671 8 0.998427
val 1513 3 3 0.981135 3 0.999272
val 1518 3 3 0.984784 3 0.999598
val 1537 8 8 0.914608 8 0.999637
val 1571 8 8 0.992653 8 0.999996
val 1606 3 3 0.837957 3 0.958670
val 1624 3 3 0.982872 3 0.999600
val 1630 3 3 0.991777 3 0.999197
val 1644 3 3 0.993449 3 0.999826
val 1707 8 8 0.997599 8 0.999996
val 1726 3 3 0.706597 3 0.980323
val 1750 3 3 0.958902 3 0.999546
test 13 3 3 0.992446 3 0.999765
test 18 8 8 0.813889 8 0.959862
test 127 8 8 0.982789 8 0.999747
test 143 3 3 0.998990 3 0.999991
test 193 3 3 0.997966 3 0.999901
test 213 3 3 0.991696 3 0.999472
test 249 8 8 0.877465 8 0.973790
test 354 3 3 0.923335 3 0.976418
test 383 8 8 0.991875 8 0.999887
test 394 8 8 0.983342 8 0.996251
test 469 3 3 0.865274 3 0.984988
test 477 3 3 0.942388 3 0.997517
test 489 3 3 0.904026 3 0.919554
test 524 8 8 0.694840 8 0.918571
test 529 3 3 0.806103 3 0.979492
test 534 8 8 0.971754 8 0.998082
test 544 8 8 0.965606 8 0.967780
test 575 3 3 0.949879 3 0.992902
test 576 3 3 0.946440 3 0.999748
test 607 3 3 0.573754 8 0.596121
test 612 8 8 0.941873 8 0.938850
test 639 8 8 0.886434 8 0.907710
test 684 8 8 0.956287 8 0.998060
test 686 8 8 0.973830 8 0.999327
test 706 3 3 0.994578 3 0.999820
test 729 3 3 0.993316 3 0.999837
test 814 8 8 0.742206 8 0.960049
test 859 3 3 0.995934 3 0.999967
test 865 3 3 0.990219 3 0.999513
test 898 8 8 0.885222 8 0.998832
test 908 3 3 0.983411 3 0.999609
test 955 8 8 0.794652 8 0.937167
test 965 3 3 0.934534 3 0.997293
test 992 3 3 0.969433 3 0.987052
test 997 8 8 0.943848 8 0.998151
test 999 3 3 0.974478 3 0.994412
test 1028 8 8 0.952381 8 0.973981
test 1042 3 3 0.989436 3 0.999735
test 1052 3 3 0.967604 3 0.995560
test 1125 3 3 0.990978 3 0.999698
test 1154 8 8 0.992415 8 0.999769
test 1175 8 8 0.992305 8 0.999955
test 1195 8 8 0.858405 8 0.994105
test 1202 3 3 0.824804 3 0.983658
test 1255 3 3 0.997059 3 0.999992
test 1260 3 3 0.987420 3 0.999950
test 1271 8 8 0.837197 8 0.959726
test 1284 8 8 0.941519 8 0.995492
test 1305 8 8 0.990485 8 0.999970
test 1315 8 8 0.997729 8 0.999971
test 1325 8 8 0.983321 8 0.998611
test 1332 3 3 0.984804 3 0.999725
test 1468 8 8 0.822622 8 0.992836
test 1475 3 3 0.994534 3 0.999978
test 1478 3 3 0.994880 3 0.999928
test 1498 3 3 0.992633 3 0.999527
test 1511 8 8 0.908852 8 0.994340
test 1544 8 8 0.963364 8 0.999968
test 1548 3 3 0.975350 3 0.995212
test 1581 8 8 0.999212 8 1.000000
test 1632 3 3 0.696251 8 0.657902
test 1637 8 8 0.997821 8 0.999998
test 1664 8 8 0.993159 8 0.999999
test 1666 8 8 0.969222 8 0.996650
test 1685 8 8 0.993178 8 0.999999
test 1690 3 8 0.597580 8 0.939297
test 1729 3 3 0.704321 8 0.997930
test 1743 8 8 0.970585 8 0.999133
test 1756 3 3 0.984877 3 0.999428
test 1765 3 8 0.579388 8 0.941648
test 1770 3 3 0.986629 3 0.991845
test 1790 8 8 0.865594 8 0.995191
"""
REPRESENTATIONS = ("pixels", "features")
THRESHOLDS = (0.50, 0.85, 0.95)
SCORE_TOLERANCE = 0.001
PREDICTIONS_PATH = "output/predictions.csv"
RESULTS_PATH = "output/results.json"


@dataclass(frozen=True)
class Prediction:
    split: str
    truth: int
    prediction: int
    score: float
    accepted: bool


def reference():
    rows = {}
    for line in REFERENCE_ROWS.splitlines():
        split, image_id, truth, pixels, pixel_score, features, feature_score = line.split()
        rows[int(image_id)] = (
            "validation" if split == "val" else "test",
            int(truth),
            {"pixels": (int(pixels), float(pixel_score)), "features": (int(features), float(feature_score))},
        )
    return rows


REFERENCE = reference()
VALIDATION = [row for row in REFERENCE.values() if row[0] == "validation"]
ACCURACY = {
    name: sum(truth == models[name][0] for _, truth, models in VALIDATION) / len(VALIDATION)
    for name in REPRESENTATIONS
}
WINNER = max(REPRESENTATIONS, key=ACCURACY.get)


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def integer(value):
    number = float(str(value))
    require(number.is_integer(), f"Expected a whole number, found {value!r}.")
    return int(number)


def proportion(value):
    text = str(value).strip().replace(",", ".")
    factor = 100 if text.endswith("%") else 1
    number = float(text.rstrip("%")) / factor
    require(math.isfinite(number) and 0 <= number <= 1, f"Expected a proportion, found {value!r}.")
    return number


def read_text(root, name):
    try:
        return (root / name).read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        raise ValueError(f"{name} is missing. Save it before running the checks.") from None
    except (OSError, UnicodeError):
        raise ValueError(f"{name} must be readable UTF-8 text.") from None


def read_predictions(root):
    text = read_text(root, PREDICTIONS_PATH).lstrip("\r\n")
    header = text.splitlines()
    require(header, f"{PREDICTIONS_PATH} is empty. Save predictions for the validation and test splits.")
    delimiter = max((",", ";", "\t"), key=header[0].count)
    table = csv.DictReader(io.StringIO(text), delimiter=delimiter, strict=True)
    columns = {name.strip().casefold(): name for name in table.fieldnames or []}
    required = ("id", "split", "truth", "prediction", "score", "accepted")
    missing = [name for name in required if name not in columns]
    require(not missing, f"{PREDICTIONS_PATH} is missing {', '.join(missing)}.")
    rows = {}
    for line in table:
        try:
            image_id, split, truth, prediction, score, accepted = (
                line[columns[name]].strip().casefold() for name in required
            )
            image_id = integer(image_id)
            truth, prediction = integer(truth), integer(prediction)
            if accepted not in ("true", "false"):
                accepted = {0: "false", 1: "true"}[integer(accepted)]
            score = proportion(score)
            if truth not in (3, 8) or prediction not in (3, 8) or score < 0.50:
                raise ValueError("Expected 3 or 8 as labels and a maximum class probability of at least 0.50.")
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{PREDICTIONS_PATH} row {table.line_num}: {exc}") from None
        require(image_id not in rows, f"{PREDICTIONS_PATH} repeats image ID {image_id}.")
        rows[image_id] = Prediction(split, truth, prediction, score, accepted == "true")
    return rows


def read_summary(root):
    text = read_text(root, RESULTS_PATH)
    try:
        summary = json.loads(text)
    except (ValueError, RecursionError):
        raise ValueError(f"{RESULTS_PATH} must contain readable JSON.") from None
    require(isinstance(summary, dict), f"{RESULTS_PATH} must contain a results object.")
    return summary


def chosen_policy(summary):
    name = summary.get("representation")
    require(isinstance(name, str) and name.strip().casefold() in REPRESENTATIONS,
            f"{RESULTS_PATH} must name pixels or features as the representation.")
    return name.strip().casefold(), proportion(summary.get("threshold"))


def coverage(rows):
    require(rows.keys() == REFERENCE.keys(),
            f"{PREDICTIONS_PATH} must contain 72 validation IDs and 72 test IDs from the supplied split. "
            f"Missing IDs: {len(REFERENCE.keys() - rows.keys())}. Unexpected IDs: {len(rows.keys() - REFERENCE.keys())}.")
    for image_id, row in rows.items():
        split, truth, _ = REFERENCE[image_id]
        require((row.split, row.truth) == (split, truth),
                f"Check the supplied split and truth label for image {image_id}.")


def check_predictions(rows, summary):
    name, _ = chosen_policy(summary)
    for image_id, row in rows.items():
        if image_id in REFERENCE:
            prediction, score = REFERENCE[image_id][2][name]
            require(row.prediction == prediction and abs(row.score - score) <= SCORE_TOLERANCE,
                    f"Image {image_id} has a different label or score from the fitted {name} head. "
                    "Check the training IDs, representation, and maximum class probability.")
    require(rows.keys() & REFERENCE.keys(), "Save the predictions for the designated image IDs.")


def check_validation_accuracy(summary):
    accuracies = summary.get("validation_accuracy")
    require(isinstance(accuracies, dict), f"{RESULTS_PATH} must give validation_accuracy for both heads.")
    for name, expected in ACCURACY.items():
        require(name in accuracies and abs(proportion(accuracies[name]) - expected) <= 0.005,
                f"The {name} validation accuracy must come from the supplied validation split.")


def choose_threshold(name):
    candidates = []
    for threshold in THRESHOLDS:
        accepted = [(truth, models[name][0]) for _, truth, models in VALIDATION
                    if models[name][1] >= threshold]
        if len(accepted) * 4 >= len(VALIDATION) * 3:
            errors = sum(truth != prediction for truth, prediction in accepted)
            candidates.append((errors, -len(accepted), threshold))
    return min(candidates)[2]


def check_validation_policy(summary):
    name, threshold = chosen_policy(summary)
    require(name == WINNER, "Choose the higher validation accuracy, using pixels for a tie.")
    require(threshold in THRESHOLDS and threshold == choose_threshold(name),
            "Choose the threshold on validation. Keep review within 25%, minimize accepted errors, "
            "then prefer more accepted examples and the lower threshold.")


def check_acceptance(rows, summary):
    name, threshold = chosen_policy(summary)
    require(threshold in THRESHOLDS, "Set the threshold to 0.50, 0.85, or 0.95 before evaluating acceptance.")
    require(rows, f"{PREDICTIONS_PATH} has no prediction rows.")
    for image_id, row in rows.items():
        expected = row.score >= threshold
        if row.accepted == expected:
            continue
        record = REFERENCE.get(image_id)
        if record and abs(row.score - threshold) <= SCORE_TOLERANCE:
            score = record[2][name][1]
            if abs(row.score - score) <= SCORE_TOLERANCE and row.accepted == (score >= threshold):
                continue
        raise ValueError(f"Image {image_id} has the wrong accepted flag. Use the same inclusive threshold in both splits.")


def check_test_counts(rows, summary):
    test = [row for row in rows.values() if row.split == "test"]
    require(test, f"{PREDICTIONS_PATH} must include test rows to check the test counts.")
    accepted = [row for row in test if row.accepted]
    expected = {
        "accepted": len(accepted),
        "reviewed": len(test) - len(accepted),
        "accepted_errors": sum(row.truth != row.prediction for row in accepted),
    }
    counts = summary.get("test")
    require(isinstance(counts, dict), f"{RESULTS_PATH} must include a test count object.")
    for name, value in expected.items():
        require(name in counts and integer(counts[name]) == value,
                f"The test {name} count does not match the saved test predictions.")


def review_chart(root):
    path = root / "output/review.png"
    try:
        with Image.open(path, formats=["PNG"]) as image:
            image.verify()
        with Image.open(path, formats=["PNG"]) as image:
            channels = image.convert("RGB").getextrema()
    except FileNotFoundError:
        raise ValueError("Save the test review chart as output/review.png.") from None
    except (OSError, SyntaxError, Image.DecompressionBombError):
        raise ValueError("output/review.png must be a readable PNG.") from None
    require(any(low != high for low, high in channels),
            "output/review.png is blank. Save the figure after drawing the test counts.")


def decision_brief(root):
    require(read_text(root, "output/decision.md").strip(),
            "Write your review decision and measured counts in output/decision.md.")


def evaluated(action, *args):
    try:
        return action(*args), None
    except (ValueError, csv.Error) as exc:
        return None, str(exc)


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    rows, rows_problem = evaluated(read_predictions, submission_dir)
    summary, summary_problem = evaluated(read_summary, submission_dir)
    return [
        ("predictions: designated IDs and labels", rows_problem or evaluated(coverage, rows)[1]),
        ("predictions: fitted head scores", rows_problem or summary_problem or evaluated(check_predictions, rows, summary)[1]),
        ("validation: both accuracies", summary_problem or evaluated(check_validation_accuracy, summary)[1]),
        ("validation: representation and threshold", summary_problem or evaluated(check_validation_policy, summary)[1]),
        ("predictions: acceptance flags", rows_problem or summary_problem or evaluated(check_acceptance, rows, summary)[1]),
        ("results: test counts", rows_problem or summary_problem or evaluated(check_test_counts, rows, summary)[1]),
        ("review chart: saved PNG", evaluated(review_chart, submission_dir)[1]),
        ("decision brief: saved text", evaluated(decision_brief, submission_dir)[1]),
    ]
