"""Instructor completion. Copy over assignment.py in a fresh assignment export."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import confint_proportions_2indep
import pandas as pd
from scipy.stats import ttest_rel


def run(input_dir, cutoff, output):
    roster = pd.read_csv(input_dir / "roster.csv", dtype={"person_id": "string"})
    events = pd.read_csv(input_dir / "events.csv", dtype={"person_id": "string"})
    roster["assigned_at"] = pd.to_datetime(roster["assigned_at"], format="ISO8601", utc=True)
    events["event_at"] = pd.to_datetime(events["event_at"], format="ISO8601", utc=True)
    timings = pd.read_csv(input_dir / "timings.csv", dtype={"scheduler_id": "string"})
    output.mkdir(parents=True, exist_ok=True)

    pairs = timings.pivot(index="scheduler_id", columns="interface", values="minutes").dropna()
    change = pairs.illustrated - pairs.plain
    interval = ttest_rel(pairs.illustrated, pairs.plain).confidence_interval()
    report = {"pilot": {"pairs": len(change), "difference": float(change.mean()),
                        "low": float(interval.low), "high": float(interval.high)}}

    enrolled = roster.loc[roster.assigned_at <= cutoff].copy()
    enrolled["window_end"] = enrolled.assigned_at + pd.Timedelta(hours=48)
    joined = enrolled.merge(events, how="left", on="person_id")
    visible = joined.event_at.le(cutoff)
    within = joined.event_at.between(joined.assigned_at, joined.window_end)
    open_window = enrolled.window_end.gt(cutoff)
    for event in ["confirmed", "opt_out"]:
        people = joined.loc[visible & within & joined.event.eq(event), "person_id"]
        enrolled[event] = enrolled.person_id.isin(people).astype("Int64")
        enrolled.loc[open_window, event] = pd.NA
    enrolled[["person_id","arm","confirmed","opt_out"]].to_csv(output/"participants.csv", index=False)

    report["arms"] = {}
    for arm, group in enrolled.groupby("arm"):
        report["arms"][arm] = {"assigned": len(group), "complete": int(group.confirmed.count()),
                               "confirmed": int(group.confirmed.sum()), "opt_out": int(group.opt_out.sum())}
    report["status"] = "hold" if open_window.any() else "ready"
    report["effect"] = None
    if report["status"] == "ready":
        summary = enrolled.groupby("arm").confirmed.agg(["mean", "count"])
        rates = summary["mean"].astype(float)
        difference = rates.illustrated - rates.plain
        a, b = report["arms"]["illustrated"], report["arms"]["plain"]
        low, high = confint_proportions_2indep(a["confirmed"], a["assigned"], b["confirmed"], b["assigned"],
                                              method="newcomb", compare="diff")
        report["effect"] = {"difference": difference, "low": low, "high": high,
                            "relative_lift": rates.illustrated / rates.plain - 1 if rates.plain else None,
                            "target": "above" if low > .03 else "below" if high < .03 else "overlaps"}
        fig, ax = plt.subplots(figsize=(7, 2.5))
        ax.errorbar(100*difference, 0, xerr=[[100*(difference-low)], [100*(high-difference)]],
                    fmt="o", capsize=5, label="95% Newcombe interval")
        ax.axvline(0, color="gray")
        ax.axvline(3, color="#00786e", linestyle="--", label="Worthwhile gain")
        ax.set(yticks=[], xlabel="Additional confirmations per 100 people assigned")
        ax.legend()
        fig.tight_layout()
        fig.savefig(output/"effect.png")
        plt.close(fig)
    (output/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("inputs"))
    parser.add_argument("--cutoff", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.input, pd.Timestamp(args.cutoff), args.output)
