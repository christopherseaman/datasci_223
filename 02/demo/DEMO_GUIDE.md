# Run the Week 02 demos locally

From a fresh copy of the repository, set up the project with uv.

```bash
cd 02/demo
uv sync --frozen
```

In VS Code select the `02/demo/.venv` kernel (Python 3.13, Polars 2.2.0). Run each notebook from the top. Each can generate the same 150,000 synthetic sensor records independently. An existing dataset takes precedence. Use a fresh folder if the counts differ.

- [Demo 1. Audit the wearable feed](01a_streaming_filter.ipynb) · 58,865 records survive both filters.
- [Demo 2. Reconcile the night counts](02a_lazy_join.ipynb) · 57 nights lose coverage and two gain it.
- [Demo 3. Choose a collection problem](03a_batch_report.ipynb) · Compare the two gaps with and without February 4.

## Run Demo 3 from a terminal

From `02/demo`, skip the first command if a notebook already generated the sample.

```bash
uv run python generate_demo_data.py --rows 150000 --output-dir data
uv run python 03a_batch_report.py --config 03a_config.yaml
```

The command prints its query plan and writes 12 groups to `outputs/sleep_hrv_report.parquet` and `outputs/sleep_hrv_report.csv`. Run Demo 3 for the value and coverage checks.
