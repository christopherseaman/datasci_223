# Assignment 05 checks

The checker reads the files in `output/` and uses course labels for the training majority, validation, and test splits.

| File | What passes |
| :--- | :--- |
| `baseline.json` | `accuracy` matches the training majority dummy's accuracy on validation. |
| `validation_scores.csv` | One finite score from 0 to 1 for each validation ID and each model. |
| `selection.json` | A listed model and cutoff give the most true positives with at most 135 flags. Ties favor fewer flags, then logistic, then the smaller cutoff. |
| `validation_confusion.csv` | All four counts match the saved scores at the selected cutoff. |
| `validation_confusion.png` | A readable PNG with visible content. |
| `validation_error.csv` | One validation item whose true and predicted labels match the chosen rule's misroute. |
| `test_predictions.csv` | Every test ID appears once with a finite score from 0 to 1. Predictions match the saved cutoff. Scores achieve ROC AUC above 0.5 and the rule catches at least one test sneaker. |

The plots and written observation support your interpretation. Review the notebook to confirm it shows the selected matrix and explains the validation and test queue sizes.
