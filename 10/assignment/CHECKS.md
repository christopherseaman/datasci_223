# Reminder report checks

Run `python3 check_assignment.py` after saving both releases. The checker uses the saved CSV, JSON, and PNG files shown in the handout. The checker reads the original course release to reproduce the expected values.

| Check | What to inspect |
| --- | --- |
| Timing pilot | Both reports have the same complete-pair count, illustrated-minus-plain duration, and paired 95% interval. |
| Early and final rosters | Every person assigned by the cutoff has one row in their original arm. |
| Early and final outcomes | Each closed window has binary outcomes. Both fields are empty for an open window. |
| Early and final reports | Arm counts reconcile with the participant table. A hold has `effect` set to `null`. |
| Final effect | The difference, Newcombe interval, relative lift, and target use the reported units. |
| Final PNG | `effect.png` opens and contains visible content. Review its axis, interval, and two thresholds yourself. |
