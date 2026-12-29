# Assignment 6: Compare two image classifiers

Nadia, the analyst reviewing a digit scanner, asks whether a convolutional network changes which handwritten digits get misclassified. Train a Dense baseline and a CNN, choose their epochs on validation data, then compare both models on the same held-out images.

The supplied loader uses scikit-learn’s 1,797 handwritten digits. Each sample is an 8×8 grayscale image. The split holds 1,077 training images, 360 validation images, and 360 test images.

## Setup

From this folder, use Python 3.12 and install the requirements.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open `assignment.ipynb` in Jupyter or VS Code with this environment as its kernel. Run cells from top to bottom. The dataset ships with scikit-learn.

## 1. Fit the Dense baseline

Adapt [Demo 2](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/main/06/demo/02_digits_dense.ipynb). Use Flatten, a hidden ReLU layer, and ten softmax outputs. Inspect the model summary and fit with the supplied helper. The helper restores the epoch with the lowest validation loss. Save the model's held-out results in Part 2.

## 2. Fit the CNN and compare on held-out images

Adapt [Demo 3](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/main/06/demo/03a_digits_compare.ipynb). Give the CNN at least one convolution and pooling layer before the classifier head. Use the existing split and training helper. Draw both validation-loss curves with the selected epochs marked. Freeze both models, then predict classes on the same test rows. Save accuracy and each confusion matrix with rows for true labels and columns for predicted labels in digit order 0–9. Each model should correctly classify at least half of the test images. Either model can score higher.

## 3. Explain one class confusion

Export every test index with its true label and both predictions. Find one off-diagonal pair with errors in at least one model. Use the helper to show examples and write a short explanation grounded in a visible stroke, gap, or shape. Start the note with four integers in the order `true_label,wrong_label,dense_count,cnn_count`. For example, `3,8,2,1` means that the Dense classifier predicted 8 for two true 3s and the CNN did so once. Write this note from a notebook cell, using the counts computed from your prediction table. Finish the note with your observation. Keep the test results for reporting.

## Check and submit

| File in `output/` | Checkpoint |
| :--- | :--- |
| `dense_results.json` and `cnn_results.json` | Each contains `accuracy` and a 10×10 `confusion_matrix` that agree with the prediction table. |
| `validation_loss.png` | Both validation curves show the epoch each model kept. |
| `held_out_predictions.csv` | Exactly one row per test image, with `test_index`, `true_label`, `dense_label`, and `cnn_label`. |
| `confused_pair.png` | Images labeled with truth and both predictions for the chosen class pair. |
| `error_notes.md` | The selected pair and both counts agree with the CSV. A brief observation describes the examples. |

Run the notebook to save your results. Its last cell checks the files in `output/`. You can run the same checks any time from this folder.

```bash
python3 check_assignment.py
```

GitHub Actions checks the committed files in `output/`. Commit those files with your completed notebook and any local files it uses. See [CHECKS.md](CHECKS.md) for the expected artifacts and [hints](hints.md) if you get stuck.
