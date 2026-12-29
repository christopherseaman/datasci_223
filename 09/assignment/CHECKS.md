# Assignment 09 checks

Run `python3 check_assignment.py` from the assignment directory.

| Check | Complete when |
| --- | --- |
| Predictions and IDs | `output/predictions.csv` contains each validation and test image once, with its supplied split and truth label. |
| Predictions and scores | The predicted labels and maximum class probabilities match the declared fitted head. |
| Validation accuracies | `output/results.json` reports both heads' accuracies on validation. |
| Validation rule | The chosen head and threshold follow the validation accuracy, review budget, and tie rules. |
| Acceptance | The validation and test flags both use the saved inclusive threshold. |
| Test counts | The accepted, reviewed, and accepted-error counts agree with the test predictions. |
| Review chart | `output/review.png` contains the test review chart. |
| Decision brief | `output/decision.md` contains the brief. The instructor reads its reasoning. |
