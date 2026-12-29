# Assignment 09: The Archive Review Desk

Archive lead Maya Chen needs a review queue for real handwritten 3s and 8s.
Some cards can go straight into the catalog. Send the uncertain cards to a
person. Compare raw pixels and frozen features before setting the review rule.

Run from this directory with Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python assignment.py
python3 check_assignment.py
```

On Windows, activate the environment with `.venv\Scripts\activate`. The
scikit-learn digits data comes with the package. The script runs on CPU.
Complete the three functions marked TODO in `assignment.py`.

## 1. Build the representations

The starter splits the 3 and 8 examples by ID into train, validation, and
test. Keep those IDs. The provided encoder learns to classify digits 0, 1,
2, 4, 6, and 7. Extract its fixed ReLU activations for the target examples.
The other representation is the 64 scaled pixels. Fit a logistic regression
with default settings for each representation on the target training rows.
Use the provided weights and keep the supplied split for both heads.

## 2. Freeze a review rule on validation

Compare the heads by validation accuracy. Break ties in favor of pixels.
Evaluate thresholds 0.50, 0.85, and 0.95 for the chosen head. A score is the
largest estimated class probability. Accept examples with scores at least
equal to the threshold. Maya can review at most one quarter of the
validation examples. Among thresholds within budget, choose the fewest
accepted errors, then the most accepted examples, then the lowest threshold.

## 3. Evaluate on the test set

Keep that representation and threshold. The starter writes the predictions,
accepted flags, counts, and chart from your decisions. The test review
fraction can exceed the validation budget.

Write `output/decision.md` in your own words. Name the chosen representation
and threshold, report the test review count and accepted errors, explain
whether Maya’s validation budget held on test, and name one limit of the
evidence. The dataset provides no writer IDs for checking writer-level
independence.

| Output | What to inspect |
| :--- | :--- |
| `output/predictions.csv` | One row per validation and test image, with ID, split, truth, prediction, score, and accepted flag |
| `output/results.json` | Validation accuracy for each representation, chosen representation and threshold, and test counts |
| `output/review.png` | Test cases accepted correctly, accepted in error, and sent for review |
| `output/decision.md` | A decision brief that uses the measured counts |

Commit `assignment.py` and the four files in `output/`. The instructor
reads the brief. The [checks](CHECKS.md) cover the designated examples,
the validation rule, and whether the saved outputs agree.
