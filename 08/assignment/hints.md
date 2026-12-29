# Hints for the shipment review detective

- Inspect the user and tool messages by role. A tool message's name tells
  you which lookup produced the dictionary in its content.
- Trace three stages on paper: no lookup yet, shipment returned, policy
  returned. Write down one action for each stage.
- A tool may return an error record. Check it before reading evidence
  fields. Validate the policy ID and threshold before applying the rule.
- `True` and `False` are not valid numbers here, even though Python
  counts `bool` as an `int`. Accept a temperature or threshold only when
  `type(value) in (int, float)`.
- A temperature exactly at the maximum meets the temperature rule.
  The logger rule can still require review.
- Run `python assignment.py` after changing the model. Compare the known
  shipment trace with the shorter unknown shipment trace before running tests.
