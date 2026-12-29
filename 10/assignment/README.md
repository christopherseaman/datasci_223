# The Great Reminder Rematch

Maya’s scheduling team has a second release from six fictional clinics. One colleague wants to ship the illustrated reminder immediately. Another suspects scheduler practice made the illustrated interface look faster. Investigate the timing pilot and the patient trial separately.

## Run the investigation

From this folder, install dependencies and complete the report in `assignment.py`. The three source CSVs come with the assignment. Save the early and final artifacts in the folders below.

```bash
python -m pip install -r requirements.txt
python assignment.py --cutoff 2026-05-15T00:00Z --output output/early
python assignment.py --cutoff 2026-05-17T00:00Z --output output/final
python3 check_assignment.py
```

Use `--input <directory>` to practice with another release that has the same columns. Both arms have participants by the cutoff. The starter normalizes ISO 8601 timestamps to UTC and keeps IDs as text, including leading zeros. The course grades the saved artifacts from the supplied release. Commit `output/early/participants.csv`, `output/early/report.json`, `output/final/participants.csv`, `output/final/report.json`, and `output/final/effect.png`. See [local grading checks](CHECKS.md) for details.

## 1. Did the same schedulers finish sooner?

Each row in `timings.csv` records one scheduler, interface and task duration. Match schedulers by ID. Some tried only one interface. For complete pairs, report the integer number of pairs, mean difference in minutes (illustrated minus plain) and a paired 95% t interval. These pilot timings are available at both release dates. Store the answer in `report.json` under `pilot`, with keys `pairs`, `difference`, `low`, and `high`. The data omits interface order, so the paired difference alone cannot distinguish practice from an interface effect.

## 2. Who has a complete outcome window?

Start from `roster.csv` and include everyone assigned by the cutoff exactly once, in their original arm. A later delivery of the other version leaves that assignment intact. Join on person ID. Count a confirmation or opt-out only if its timestamp lies between assignment and 48 hours afterward, including both endpoints, and is visible at the release cutoff. Count repeated events once per person.

Write `participants.csv` with columns `person_id,arm,confirmed,opt_out`. For each outcome, use 0 or 1 when all 48 hours were observable. Leave both fields empty when the window is still open, including early responders. Assume the event feed was operating throughout the release.

## 3. Is Maya ready to act?

In `report.json`, set `status` to `hold` if anyone has an open window or `ready` otherwise. Here `ready` means the people in this release completed follow-up. A rollout decision still requires the planned end of the study. Under `arms`, include an object for each arm with integer `assigned`, `complete`, `confirmed`, and `opt_out` counts. The last two count outcomes among people with complete follow-up.

For a hold, set `effect` to JSON `null`. For a mature release, include these fields under `effect`:

| Field | Meaning |
| --- | --- |
| `difference` | Illustrated confirmation rate minus plain rate, expressed as a proportion |
| `low`, `high` | Endpoints of the 95% Newcombe interval for the independent rate difference, as in demo 3 |
| `relative_lift` | Illustrated rate / plain rate − 1, or JSON `null` for zero plain confirmations |
| `target` | `above` if the whole interval is above 0.03, `below` if all below, or `overlaps` otherwise |

For the mature release, also save `effect.png`. Label the axis in percentage points, show the estimated difference with its interval, and mark zero and the clinic’s worthwhile gain of three percentage points. Use consistent units for the estimate and both thresholds. The checker recomputes numeric results, verifies the roster, and checks that it can open a nonblank PNG. Inspect the chart yourself to verify the labels and marks.

**Handoff to Maya.** Use the chart to explain which release can support a decision, whether the data establish a worthwhile gain, and how the opt-out counts affect your interpretation. Multiple recommendations can fit the same interval.
