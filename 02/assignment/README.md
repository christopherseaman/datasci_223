# Assignment 02: Audit a diabetes diagnosis report

**Points:** Pass/Fail (autograded)  
**Skills:** Polars lazy execution, joins, group-by aggregation, streaming collection

## Overview

Clinic coding lead Maya Chen can audit one site's charts this month. She wants to start with the site that has the highest share of patients with a recorded type 2 diabetes diagnosis. The draft counts diagnosis rows as patients and builds the site list from the diabetes cases. Check the rows behind that draft before you recommend a site.

The synthetic EHR files include:

- **Patients** (demographics + home site)
- **Sites** (clinics/hospitals)
- **Events** (ICD-10 diagnoses)
- **Code lookups** (ICD-10 dictionary)

The report describes recorded diagnoses among patients with a qualifying diagnosis event at each site.

## Assignment Structure

```
assignment/
├── assignment.ipynb           # YOUR WORK GOES HERE
├── assignment.md              # Notebook source (jupytext)
├── config.yaml                # Paths + filters
├── refs/                      # Source code dictionaries
├── CHECKS.md                  # What the grader checks
├── check_assignment.py       # Run the checks on saved outputs
├── requirements.txt
└── generate_test_data.py
```

## Setup

### 1. Create virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Generate synthetic data

```bash
python3 generate_test_data.py --size small --output-dir data
```

This creates:
- `data/patients.parquet`
- `data/sites.parquet`
- `data/events.parquet`
- `data/icd10_codes.parquet`

The generator reads the bundled source dictionaries from `refs/`.

### 3. Open the notebook

```bash
jupyter notebook assignment.ipynb
```

## Tasks

1. **Find the diagnosis records.** Inspect all four schemas with lazy scans. Parse the event timestamp, then keep ICD-10-CM records at or after `data.start_date`. Use the event's site as the place where the patient was seen. The patient table records the patient's home site.

2. **Check what the draft counted.** Use Lecture 02's diagnosis table and Demo 2's row-grain check. At each site, count eligible rows and distinct patients. Repeat both counts for code strings that start with the configured prefix. If one patient had two matching diagnoses and one other patient had an eligible diagnosis at that site, the four counts are 3, 2, 2, and 1. A patient can count once at each site they visited.

   Write one row per site with an eligible diagnosis record to the configured evidence CSV, `outputs/site_dx_evidence.csv`. Include `site_id`, `diagnosis_rows`, `patients_seen`, `diabetes_rows`, and `diabetes_patients`. Save this evidence before applying the minimum, including sites with zero diabetes rows and zero diabetes patients.

3. **Release the report.** Keep sites with `patients_seen` at least `processing.min_patients_per_site`, including eligible sites with zero cases. Join site metadata, calculate the unrounded patient fraction, and use streaming collection. Write the same six columns and values to `outputs/site_dx_prevalence.parquet` and `outputs/site_dx_prevalence.csv`: `site_id`, `site_name`, `site_type`, `patients_seen`, `diabetes_patients`, and `diabetes_prevalence`. File paths come from the YAML.

4. **Choose a site.** Sort the report by the unrounded recorded fraction from highest to lowest. Break ties by ascending `site_id`. Write one row with `site_id`, `diabetes_patients`, and `patients_seen` to the configured review CSV, `outputs/site_dx_review.csv`. SITE-002 has the largest case count in the standard sample. Check whether it also leads by fraction before sending Maya your recommendation.

## Check your work

Generate the small release with the supplied configuration. Restart your notebook kernel and run all cells. The last cell checks the files your notebook saved. You can run the same checks from the terminal.

```bash
python check_assignment.py
```

Commit `assignment.ipynb` and the four files under `outputs/`, then push to your fork. GitHub checks the saved files on each push. See [what the checks look for](CHECKS.md) and the [Polars tips](TIPS.md).
