# Run the Week 02 demos locally

Open `02/demo` from a fresh copy of the repository in VS Code. Select a Python 3.12 Jupyter kernel in each notebook, then run all cells. Each notebook installs its dependencies and generates the same 150,000-segment sample if the data folder is empty. A fresh copy gives you the files and counts used in the lecture.

- [Demo 1. Audit the wearable feed](01a_streaming_filter.ipynb)
- [Demo 2. Find the 55-night discrepancy](02a_lazy_join.ipynb)
- [Demo 3. Decide which collection problem to investigate](03a_batch_report.ipynb)

## Run Demo 3 from a terminal

Use a Python 3.12 environment. From the repository root in a fresh copy, run the same script that Demo 3 calls.

```bash
cd 02/demo
python -m pip install -r requirements.txt
python generate_demo_data.py --rows 150000 --output-dir data
python 03a_batch_report.py --config 03a_config.yaml
```

The command prints its query plan and writes 12 groups to `outputs/sleep_hrv_report.parquet` and `outputs/sleep_hrv_report.csv`. Run Demo 3 for the value and coverage checks.
