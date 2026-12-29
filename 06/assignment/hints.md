# Hints

## Dense and CNN shapes

Each model receives an `(8, 8, 1)` image. Flatten before the Dense baseline’s first hidden layer. In the CNN, keep spatial dimensions through convolution and pooling. Flatten the result before the classifier head. Compare the shapes and parameter counts in both summaries.

## Epoch selection

The helper keeps the weights with the lowest validation loss. If you see accuracy improve while validation loss gets worse, inspect the curve before interpreting that change. Revisit settings using the validation set.

## Held-out predictions

Each prediction row has one probability per class. Use `argmax(axis=1)` for one class per image. Preserve the supplied test indices when building the table, since they locate the source images.

## Error analysis

Read a confusion matrix row as the true class. Pick a column other than the diagonal and count this pair in both models. If truth is 3 and the model predicts 8, count only images that satisfy both conditions. Pass the true and predicted labels to `plot_errors`, then look for a feature common to some of the shown mistakes.
