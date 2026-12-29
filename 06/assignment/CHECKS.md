# Assignment 06 checks

The checker reads the files in `output/` and uses the course's held-out digits split to check IDs and true labels.

| File | What passes |
| :--- | :--- |
| `held_out_predictions.csv` | Each of the 360 held-out indices appears once, with the matching true label and two predictions from 0 through 9. |
| `dense_results.json` and `cnn_results.json` | Each accuracy is at least 0.5. Each accuracy and 10×10 matrix match the saved predictions in digit order. |
| `validation_loss.png` and `confused_pair.png` | Both are readable PNGs with visible content. |
| `error_notes.md` | The first line gives a true label, a different predicted label, and both error counts from the CSV. At least one count is positive. The following lines contain your observation. |

Review that the validation plot marks both selected epochs and that the gallery and observation describe the chosen pair.
