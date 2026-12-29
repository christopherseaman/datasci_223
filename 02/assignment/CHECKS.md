# Assignment 02 checks

Run the last notebook cell or `python check_assignment.py` from the assignment folder. Each line reports a passing check or a fix. The checks use the small release generated with seed 42 and the supplied filters and minimum.

| File in `outputs/` | What the checks compare |
| --- | --- |
| `site_dx_evidence.csv` | The site IDs and each of the four count columns against the course release. |
| `site_dx_prevalence.parquet` | Site eligibility and label values, patient counts against your evidence, and fractions against your reported patient counts. |
| `site_dx_prevalence.csv` | Site IDs and values against your Parquet report. |
| `site_dx_review.csv` | The winning site and both patient counts against your Parquet report. |

The checker reads those four files. It accepts a different row or column order, ordinary numeric formats such as `815.0`, and extra columns such as a CSV row index. Save fractions on the 0 to 1 scale without display rounding. Keep the two patient counts so the next reader can reconstruct the fraction.
