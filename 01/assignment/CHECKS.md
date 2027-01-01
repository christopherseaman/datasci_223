# Assignment 01 checks

Run `python3 check_assignment.py` in your activated environment at any stage. Use `--local-checks` to work offline. The terminal, notebook and push workflow give feedback on saved results. Instructors run the course checks independently. Each of the eight checks is pass/fail.

Save all five files alongside `intake.py` and `follow_up.ipynb`. Use CSV headers and `index=False`. Row order, column order and equivalent numeric formats are flexible.

| File | Columns or contents | What passes |
| --- | --- | --- |
| `intake.log` | `INFO` and `WARNING` messages | Each input has a load record. Each held file has a warning naming its first failed field. |
| `batch_audit.csv` | `source,decision,field,reason,invalid_rows,held_rows` | One decision per input filename, using the first failed check and the counts below. |
| `cutoff_summary.csv` | `cutoff,count_above` | One row per final YAML cutoff, 30 and 28. Round BMI to one decimal before counting values strictly above each cutoff. |
| `review_queue.csv` | `patient_id,glucose_mg_dl,age,review_band,priority_score` | Four checks cover membership, source measurements, bands and scores. |
| `corrections.csv` | `patient_id,action` | One row per changed ID. Use `add` for someone only in your saved queue and `remove` for someone only in the draft. |

## Logging

Use `%(levelname)s:%(message)s`. Include the CSV filename and total rows read together on each `INFO` line. Each `WARNING` line must include the filename and failing field. Wording is flexible. For example, a different input might produce these messages.

```text
INFO:Loaded 36 rows from visits.csv
WARNING:visits.csv is missing visit_date
```

Repeated runs may append entries. Keep patient names and IDs out of every message.

## Batch decisions

Use the filename without `data/` for `source`. Check required columns first, then each configured range in order. Both endpoints are allowed.

| Decision | Field | Reason | Invalid rows | Held rows |
| --- | --- | --- | --- | --- |
| `release` | blank | `ok` | 0 | 0 |
| `hold` | First missing field | `missing_column` | blank | Whole file |
| `hold` | First field with invalid values | `out_of_bounds` | Count missing, nonnumeric and out of range values in that field | Whole file |

Leave blank cells empty. A missing column prevents you from measuring the number of individual invalid values.

## Review queue

Include each eligible patient exactly once. Copy `fasting_glucose_mg_dl` into `glucose_mg_dl` and preserve the patient's age. Use `review` for 100 up to but excluding 126 and `priority_review` from 126 up. Omit values below 100. Compute `priority_score` as `round(glucose - 100 + age * 0.5, 1)`.

Read the saved queue back before comparing it with the draft. The corrections check uses your saved IDs, so a single selection mistake needn't also count as a comparison mistake.

The checker reads saved results only. Verify your filter assertion locally against the original and repaired functions.
