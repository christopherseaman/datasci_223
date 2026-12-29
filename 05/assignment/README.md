# Assignment 05. Staff the sneaker inspection queue

Maya's donation sorter can send at most 135 of 300 validation images to sneaker inspection. Build a classifier that finds as many sneakers as possible under that limit. Sandals share the same conveyor. A sneaker routed past inspection is a missed positive.

## Run the assignment

Use Python 3.12 from the assignment folder. The Fashion-MNIST subset ships with this assignment, so the notebook needs no data downloads.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Edit and run `assignment.ipynb` in VS Code or Jupyter using this environment. If you prefer editing `assignment.md`, run `jupytext --to notebook assignment.md` before executing.

## 1. Establish a baseline

Use the supplied IDs and splits. Inspect a training image of each class. Fit a majority dummy, scaled logistic regression, and random forest on training only. Compute dummy validation accuracy and save it as `output/baseline.json` with an `accuracy` key. Keep the fitted logistic and forest models for Parts 2 and 3.

## 2. Choose the inspection rule

Save `output/validation_scores.csv` with one row per candidate and validation item. Its columns are `model,item_id,score`. Use `logistic` and `forest` as names. Score means the estimated probability of class 1, sneaker.

For each candidate, apply cutoffs 0.25, 0.50, 0.75, 0.90, and 1.01. An item enters inspection when its score equals or exceeds the cutoff. The last cutoff allows an empty queue. Discard rules with more than 135 validation flags. Among the remaining rules, choose the most true positives, then the fewest flags, then logistic before forest, then the smaller cutoff. Save `output/selection.json` with `model` and `cutoff` keys.

Draw the selected rule's validation confusion matrix and save `output/validation_confusion.png`. Save the same counts to `output/validation_confusion.csv` with columns `actual,prediction,count` and all four label pairs. Show one image behind a validation misroute. Save its `item_id,actual,prediction` as the only row of `output/validation_error.csv`.

## 3. Score the holdout

Apply the frozen candidate and cutoff to the bundled test images, without refitting. Save `output/test_predictions.csv` with `item_id,score,prediction`, one row per test item. Compare the validation queue count with the held-out queue count. Explain what the validation capacity says about the next batch.

## Check your work

Run the notebook to save your results. Its last cell checks the files in `output/`. You can run the same checks any time from this folder.

```bash
python3 check_assignment.py
```

GitHub Actions checks the committed files in `output/`. Commit those files with your completed notebook and any local files it uses. See [CHECKS.md](CHECKS.md) for the expected artifacts.
