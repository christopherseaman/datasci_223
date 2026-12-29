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

# Link a ranking to appointment evidence

Elena will send the scheduling team one readable chart instead of six screenshots.
Keep the ranking visible, let the reader choose a clinic, and make the weekly
denominator visible in the detail. Confirm that Bay and Juniper retain their
different kinds of missingness.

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

## Keep the overview and make a narrow detail panel

Use a dropdown rather than hover to change the clinic. A focusable native select
also works with the keyboard. The detail range is fixed at 0 to 45, so moving
from low-rate Grove to high-rate Juniper keeps the vertical distances honest.

```python
totals = weekly.groupby("clinic", as_index=False)[["eligible", "observed", "unconfirmed", "missing"]].sum()
totals["per_100"] = 100 * totals["unconfirmed"] / totals["observed"]
clinic_order = totals.sort_values("unconfirmed", ascending=False)["clinic"].tolist()
display(totals.sort_values("per_100", ascending=False).round(2))
```

```python
selected = alt.selection_point(
    name="clinic_choice", fields=["clinic"], value=[{"clinic": "Juniper"}],
    bind=alt.binding_select(options=list(sites), name="Clinic "),
)
overview = alt.Chart(totals).mark_bar(color="#28536b").encode(
    x=alt.X("per_100:Q", title="Unconfirmed per 100 observed", scale=alt.Scale(domain=[0, 45])),
    y=alt.Y("clinic:N", sort="-x", title=None),
    tooltip=["clinic:N", "observed:Q", "unconfirmed:Q", alt.Tooltip("per_100:Q", format=".1f")],
).properties(width=270, height=145, title="All clinics")

detail_base = alt.Chart(weekly).encode(
    x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[1, 16]), axis=alt.Axis(tickMinStep=1)),
    y=alt.Y("per_100:Q", title="Unconfirmed per 100 observed", scale=alt.Scale(domain=[0, 45])),
).transform_filter(selected)
points = detail_base.mark_point(filled=True, size=50, color="#28536b").encode(
    tooltip=["clinic:N", "week:Q", "unconfirmed:Q", "observed:Q", "missing:Q",
             alt.Tooltip("per_100:Q", format=".1f")],
)
notes = detail_base.transform_filter("datum.observed > 0 && datum.observed < 12").transform_calculate(
    note="datum.observed + ' observed'",
).mark_text(dy=-22, fontWeight="bold", color="#812c17").encode(text="note:N")
detail = (points + notes).properties(width=285, height=145, title="Selected clinic by week")
review = (overview & detail).add_params(selected).resolve_scale(x="independent", y="independent").properties(
    description="Choose a clinic to show its weekly rates. Missing points represent unobserved weeks.",
)
review.save("linked_detail.json")
review.save("linked_detail.html", inline=True, embed_options={"renderer": "svg"})
review.save("linked_detail.png")
review
```

### Keep the evidence outside the widget

```python
display(weekly.query('(clinic == "Bay" and week == 7) or (clinic == "Juniper" and week == 10)')[
    ["clinic", "week", "eligible", "observed", "unconfirmed", "missing", "per_100"]
])
```

**Checkpoint.** Open the saved HTML, choose Bay, and find the gap at week 7.
Choose Juniper and find the week 10 note, “8 observed.” Confirm the six bars
remain visible in both states. The table is a text alternative for those two
observations.
