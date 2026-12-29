# Assignment 05 hints

- The training majority class is tied. The dummy classifier makes a deterministic choice. Its validation accuracy is the comparison point.
- `list(model.classes_).index(1)` finds the sneaker column. The column order belongs to the fitted model.
- Compare two candidates using the same IDs and true labels. For one cutoff, `flags = scores >= cutoff`. The queue length is `flags.sum()`; the number caught is `(flags & (labels == 1)).sum()`.
- `sort_values` accepts several columns and a matching list of ascending flags. Sort only rules within the validation capacity.
- A confusion matrix contains counts. A validation error is a row where the chosen prediction differs from the given label. Reshape the corresponding flat row to 28 × 28 for plotting.
