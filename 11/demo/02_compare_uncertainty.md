---
jupyter:
  jupytext:
    formats: md,ipynb
    text_representation:
      extension: .md
      format_name: markdown
    main_language: python
  kernelspec:
    display_name: Python 3
    language: python
    name: python3
---

# Compare time and uncertainty

Elena found two conflicting rankings. Before committing the audit team, check
which clinics have lasting changes and which rates were estimated from few
appointments. Use the same cohort definition as the first comparison.

## Build the appointment release

The roster is simulated. Each row represents one appointment. A blank outcome
means its 48-hour observation window was incomplete. A zero means the
appointment remained unconfirmed after a complete window. The release covers six
clinics and 16 weeks. Base size and rate differ by clinic. Cedar changes at week
9, Bay loses its week 7 feed, and Juniper has only eight observed appointments in
week 10. These patterns are part of the fixture, not findings about real clinics.

```python
%pip -q install altair==5.5.0 pandas==2.2.3 vl-convert-python==1.8.0
```

```python
import altair as alt
import pandas as pd
from IPython.display import display

sites = {
    "Bay": (115, 0.15), "Cedar": (180, 0.12), "Grove": (85, 0.07),
    "Harbor": (420, 0.11), "Juniper": (55, 0.27), "Mission": (220, 0.10),
}
records = []
for clinic, (size, rate) in sites.items():
    for week in range(1, 17):
        eligible = size + (week % 4 - 1) * 3
        observed = eligible - week % 5
        if (clinic, week) == ("Bay", 7):
            observed = 0
        if (clinic, week) == ("Juniper", 10):
            observed = 8
        weekly_rate = rate + (week % 5 - 2) * 0.012
        if clinic == "Cedar" and week >= 9:
            weekly_rate += 0.105
        misses = round(observed * weekly_rate)
        outcomes = [0] * misses + [1] * (observed - misses) + [None] * (eligible - observed)
        records.extend((clinic, week, outcome) for outcome in outcomes)

roster = pd.DataFrame(records, columns=["clinic", "week", "confirmed"])
roster["appointment_id"] = range(1, len(roster) + 1)
roster = roster.assign(unconfirmed=roster["confirmed"].eq(0))
weekly = roster.groupby(["clinic", "week"], as_index=False).agg(
    eligible=("appointment_id", "size"),
    observed=("confirmed", "count"),
    unconfirmed=("unconfirmed", "sum"),
)
weekly["missing"] = weekly["eligible"] - weekly["observed"]
weekly["per_100"] = 100 * weekly["unconfirmed"] / weekly["observed"].where(weekly["observed"] > 0)
assert len(roster) == weekly["eligible"].sum()
assert len(weekly) == 96
display(weekly.query('(clinic == "Bay" and week == 7) or (clinic == "Juniper" and week == 10)'))
```

## Read weekly patterns on a shared scale

Each dot describes one clinic-week. Missing observations leave a blank at Bay
week 7. Track the week positions across panels. Compare Cedar weeks 1 to 8 with
weeks 9 to 16, then inspect Juniper's observed count in week 10.

```python
dots = alt.Chart(weekly).mark_point(filled=True, size=36, color="#28536b").encode(
    x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[1, 16]), axis=alt.Axis(tickMinStep=1)),
    y=alt.Y("per_100:Q", title="Per 100 observed", scale=alt.Scale(domain=[0, 45])),
    tooltip=["clinic:N", "week:Q", "unconfirmed:Q", "observed:Q",
             alt.Tooltip("per_100:Q", format=".1f")],
).properties(width=145, height=108)
multiples = dots.facet(facet=alt.Facet("clinic:N", title=None), columns=3).resolve_scale(
    x="shared", y="shared",
).properties(description="Cedar rises after week 8. No point is shown for Bay in week 7.")
multiples.save("weekly_multiples.png")
multiples
```

## Show precision beside the estimate

Week 16 has observed outcomes at all six clinics. Use a 95% Wilson interval for an
independent-binomial interpretation. The denominator is observed appointments,
and the model assumes their within-clinic outcomes behave like independent
draws. If patients repeat or patterns change by week, this interval does not
describe those sources of error.

```python
one_week = weekly.query("week == 16 and observed > 0").copy()
n = one_week["observed"]
p = one_week["unconfirmed"] / n
z = 1.96
adjustment = 1 + z**2 / n
center = (p + z**2 / (2 * n)) / adjustment
half_width = z * ((p * (1 - p) + z**2 / (4 * n)) / n) ** 0.5 / adjustment
one_week["lower"] = 100 * (center - half_width)
one_week["upper"] = 100 * (center + half_width)
display(one_week[["clinic", "observed", "per_100", "lower", "upper"]].round(2))
```

A vertical rule shows the network's 18-per-100 review threshold. Treat it as a
program reference rather than a boundary between safe and unsafe clinics.

```python
scale = alt.Scale(domain=[0, 45])
base = alt.Chart(one_week).encode(y=alt.Y("clinic:N", title=None))
ranges = base.mark_rule(strokeWidth=2, color="#28536b").encode(
    x=alt.X("lower:Q", scale=scale, title="Unconfirmed per 100 observed"),
    x2="upper:Q",
)
estimates = base.mark_point(filled=True, size=65, color="#28536b").encode(
    x=alt.X("per_100:Q", scale=scale, title="Unconfirmed per 100 observed"),
    tooltip=["observed:Q", alt.Tooltip("per_100:Q", format=".1f")],
)
threshold = alt.Chart(pd.DataFrame({"threshold": [18]})).mark_rule(
    color="#9b3f26", strokeDash=[5, 3],
).encode(x=alt.X("threshold:Q", scale=scale, title="Unconfirmed per 100 observed"))
interval_plot = (threshold + ranges + estimates).properties(
    width=440, height=170, title="Week 16 rates and 95% Wilson intervals",
    description="Dashed line marks the review threshold of 18. Juniper has the widest interval.",
)
interval_plot.save("weekly_intervals.png")
interval_plot
```

**Checkpoint.** Cedar's rise lasts across several observed weeks. Juniper has
the widest week 16 interval. Keep both observations when deciding what evidence
to hand over. Comparing intervals by eye cannot establish a difference between
two clinics.
