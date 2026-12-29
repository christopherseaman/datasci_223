# The bookmobile hold shelf

Rosa Alvarez coordinates a fictional bookmobile. The busiest stop leaves the most books on the shelf. A volunteer on a smaller route says a larger share of their holds go unclaimed. Rosa has one afternoon to inspect the records. Give her both rankings and a weekly chart that lets her see how much evidence each stop contributed.

The supplied CSV is simulated. One row represents one hold. `hold_id` is unique, `route` gives the bookmobile stop, and `week` runs from 1 to 8. `collected` is 1 for a collected hold, 0 for an uncollected hold with complete follow-up, and blank if the outcome could not be observed. The blank includes a whole week lost from one stop's feed. Keep that week in the audit table.

## Produce the review

1. Edit `assignment.py`. Write `output/route_weeks.csv` with one row for each route and week represented in the roster. Use the columns `route`, `week`, `eligible`, `observed`, `uncollected`, `missing`, and `per_100`. Here `per_100` is the uncollected count per 100 observed holds. Do not round `per_100`. Leave it blank when none were observed.
2. Save `output/route_trends.json` as an Altair Vega-Lite chart. Supply the plotted rows from a DataFrame so the JSON embeds them and opens offline. Make one panel per stop. Use one visible point or circle per observed week and leave the points unconnected. Use the same scales across all panels. Show weeks 1 to 8 across the x-axis, titled **Week**, and use a y-axis from 0 to 100 titled **Uncollected per 100 observed**. Turn off automatic domain expansion with `nice=False` if it changes an endpoint. In the tooltip, include the stop as **Route** and the denominator as **Observed**. The zero-coverage week should have no rate point. Keep that gap at its actual week position. Read the audit table when the reader cannot use hover.
3. Save `output/rankings.json` with `count_leader` and `rate_leader` as route names. Pool counts before computing each route's rate. If there is an exact tie, choose the first route alphabetically. For optional instructor feedback, write three or four sentences in `RECOMMENDATION.md`. Tell Rosa where to start for a workload question and where to start for a frequency question. Use one number from each comparison and explain what the missing week can and cannot tell her.

For an optional extension, link a pooled overview to a selectable weekly detail like Demo 3. Keep the required chart a readable static comparison.

## Run and check

From this folder in a Python 3.12 environment, install the requirements and run the script and checks:

```bash
python -m pip install -r requirements.txt
python assignment.py
python3 check_assignment.py
```

Commit `output/route_weeks.csv`, `output/rankings.json`, and `output/route_trends.json` from the supplied release. The checker compares audit rows and pooled rankings, then renders the saved Vega-Lite chart to check the points, scales, and gaps. For practice with another CSV, pass its path and a separate output folder to `assignment.py`. See [local grading checks](CHECKS.md) for details. Include `RECOMMENDATION.md` if you would like feedback on your interpretation.
