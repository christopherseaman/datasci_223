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

# Compare workload with frequency

Elena Park needs one clinic for a reminder-delivery audit. Which clinic has the
most unconfirmed appointments? Which has the highest rate? Use the same roster
for both answers, and report what was missing.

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

## Pool appointments before calculating a rate

Use observed appointments as the denominator. Confirm that Bay week 7 still has
a roster count, a missing rate, and zero observed appointments. What would change
if the missing feed were counted as a set of unconfirmed appointments?

```python
totals = weekly.groupby("clinic", as_index=False)[["eligible", "observed", "unconfirmed", "missing"]].sum()
totals["per_100"] = 100 * totals["unconfirmed"] / totals["observed"]
clinic_order = totals.sort_values("unconfirmed", ascending=False)["clinic"].tolist()
display(totals.sort_values("per_100", ascending=False).round(2))
```

## Make the ranking disagreement visible

The left panel has a zero-based count scale. The right panel has a rate scale.
Both put clinics in count order. Read the two leaders aloud before choosing a
clinic. The exact count and denominator are available in the table and tooltip.

```python
base = alt.Chart(totals).encode(
    y=alt.Y("clinic:N", sort=clinic_order, title=None),
    tooltip=["clinic:N", "unconfirmed:Q", "observed:Q", "missing:Q",
             alt.Tooltip("per_100:Q", format=".1f")],
)
counts = base.mark_bar(color="#28536b").encode(
    x=alt.X("unconfirmed:Q", title="Unconfirmed appointments", scale=alt.Scale(zero=True)),
).properties(width=250, height=180, title="Workload")
rates = base.mark_point(filled=True, color="#9b3f26", size=76).encode(
    x=alt.X("per_100:Q", title="Unconfirmed per 100 observed", scale=alt.Scale(domain=[0, 35])),
).properties(width=250, height=180, title="Frequency")
comparison = (counts | rates).resolve_scale(x="independent").properties(
    description="Harbor has the most unconfirmed appointments. Juniper has the highest rate.",
)
comparison.save("count_rate.png")
comparison
```

**Checkpoint.** Harbor leads in count, and Juniper leads in rate. Use Harbor to
size review workload. For a rate-driven audit, carry Juniper forward and check
the weekly evidence. This ranking does not explain the cause.
