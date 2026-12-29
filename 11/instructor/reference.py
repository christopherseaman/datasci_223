"""Reference completion for the bookmobile assignment."""

from argparse import ArgumentParser
import json
from pathlib import Path

import altair as alt
import pandas as pd


def main(input_path, output_dir):
    holds = pd.read_csv(input_path)
    holds["uncollected"] = holds["collected"].eq(0)
    weekly = holds.groupby(["route", "week"], as_index=False).agg(
        eligible=("hold_id", "size"),
        observed=("collected", "count"),
        uncollected=("uncollected", "sum"),
    )
    weekly["missing"] = weekly["eligible"] - weekly["observed"]
    weekly["per_100"] = 100 * weekly["uncollected"] / weekly["observed"].where(weekly["observed"] > 0)

    pooled = weekly.groupby("route", as_index=False)[["observed", "uncollected"]].sum()
    pooled["per_100"] = 100 * pooled["uncollected"] / pooled["observed"].where(pooled["observed"] > 0)
    findings = {
        "count_leader": pooled.sort_values(["uncollected", "route"], ascending=[False, True]).iloc[0]["route"],
        "rate_leader": pooled.sort_values(["per_100", "route"], ascending=[False, True]).iloc[0]["route"],
    }

    points = alt.Chart(weekly).mark_point(filled=True, color="#28536b", size=44).encode(
        x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[1, 8], nice=False)),
        y=alt.Y("per_100:Q", title="Uncollected per 100 observed", scale=alt.Scale(domain=[0, 100])),
        tooltip=[
            alt.Tooltip("route:N", title="Route"),
            alt.Tooltip("observed:Q", title="Observed"),
        ],
    ).properties(width=155, height=120)
    chart = points.facet(facet=alt.Facet("route:N", title=None), columns=2).resolve_scale(
        x="shared", y="shared",
    ).properties(
        title="Uncollected bookmobile holds by week",
        description="A blank week has no observed outcomes. All stops use the same rate scale.",
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    weekly.to_csv(output_dir / "route_weeks.csv", index=False)
    chart.save(output_dir / "route_trends.json")
    (output_dir / "rankings.json").write_text(json.dumps(findings) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("input", type=Path, nargs="?", default=Path("data/holds.csv"))
    parser.add_argument("output", type=Path, nargs="?", default=Path("output"))
    args = parser.parse_args()
    main(args.input, args.output)
