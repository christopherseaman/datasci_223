# Week 09 · Speaking notes

## What changes when the data is an image?

The stored and rescaled panels look the same because each uses matching
display limits. For CT, changing the window changes which values appear
black, gray or white. The reconstruction stays the same within each column.

## Build an input and hold out examples

The digits release gives us an image ID for the split. It cannot tell us
whether the same writer drew examples on both sides. For a patient study,
the unit to keep together is the patient when the release identifies them.

## Transfer features from another task

The encoder learned to distinguish 0 through 4. Its 32 activations might
retain strokes that separate 5 from 9. The pixel baseline tells us what
we gain or lose when we replace 64 pixel values with those activations.

## Decide which predictions need review

A high score can accompany a mistake. Read the accepted errors and the
work sent to reviewers together. Maya sets the budget. Validation
determines which rule fits it. Test shows how that rule performs on new rows.
