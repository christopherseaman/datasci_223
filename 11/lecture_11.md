# 11: More Data Visualization Techniques

Elena Park, a scheduling analyst at a fictional clinic network, needs to choose one site for a reminder-delivery audit. A volume report points to Harbor. Staff at Juniper say nearly a third of the appointments they work on end unconfirmed. Both accounts could be right. Elena has an appointment roster and a confirmation feed across six clinics and 16 weeks. She needs a comparison the scheduling team can check from the same release.

DataSci 217 introduced chart contracts, typed encodings, shared scales, and accessible labels. Keep those habits. In this investigation, changing the denominator changes the rank, a shared time axis separates a lasting gap from a single bad week, and a linked detail view makes the selected clinic's evidence visible. Week 05’s error displays used a denominator to interpret mistakes. Week 10 distinguished incomplete follow-up from an observed zero. This week uses both decisions to explain a descriptive report.

## Compare workload with frequency

Elena first asks two questions about appointments with complete follow-up:

- Where were there **the most** unconfirmed appointments? That count measures how many cases someone might review.
- Where was a complete appointment **most likely** to go unconfirmed? That proportion gives the count a denominator.

Begin with the roster because it includes appointments with no confirmation event. The release distinguishes a complete observation window with no confirmation from an incomplete feed. Only the former counts as an unconfirmed appointment. A blank feed cannot support either outcome. The audit also reports how many appointments were omitted.

| Clinic in a worked example | Eligible | Complete | Unconfirmed | Unconfirmed per 100 complete |
| --- | ---: | ---: | ---: | ---: |
| Harbor | 430 | 420 | 42 | 10 |
| Juniper | 54 | 50 | 15 | 30 |

Harbor has nearly three times as many cases to review. Juniper has three times the rate. A count-ranked bar chart and a rate-ranked dot plot can both be correct. A shared ordering makes it easier to find the same clinic in both. Two labeled axes keep counts and rates from looking comparable as lengths.

To summarize several weeks, add the numerators and denominators before dividing. In a week with one observed appointment and one miss, the rate is 100%. In a week with 99 observed appointments and nine misses, it is 9.1%. The appointment-level rate across both is 10 of 100, or 10%. Giving each week equal weight answers a different question about the average week.

![Two lists of clinics comparing the number of unconfirmed appointments and the number per 100 observed appointments. Harbor leads in count. Juniper leads in rate.](media/count_rate.png)

Across the full release, Harbor leads with 734 unconfirmed appointments. Juniper leads at 27.1 per 100 observed (223 of 823).

> Juniper has asked for a bigger denominator. The other clinics are checking their calendars.

### Reference Card: Compare two measures

| Decision | Method | Check |
| :--- | :--- | :--- |
| What are we counting? | Start with one row per appointment. Aggregate `eligible`, `observed`, and `unconfirmed` separately. | `unconfirmed ≤ observed ≤ eligible` in each group. |
| Which denominator belongs to the question? | Use `unconfirmed / observed` for the observed-appointment rate. | Keep missing observations visible as a separate count. |
| Can we line up the views? | Use the same explicit category order and independent quantitative scales. | Read two different unit labels before comparing marks. |

### Code Snippet: Pool the denominators

```python
totals = weekly.groupby("clinic")[["observed", "unconfirmed"]].sum()
totals["per_100"] = 100 * totals["unconfirmed"] / totals["observed"]
```

## LIVE DEMO!

[Open Demo 1 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/main/11/demo/01_count_rate.ipynb) · [Local notebook instructions](https://github.com/christopherseaman/datasci_223/blob/main/11/demo/README.md)

## Separate a sustained gap from a noisy week

An overall ranking sets aside time. Elena opens a **small multiple**, one chart per clinic, with the same horizontal weeks and vertical rate scale. A common scale makes two equal movements occupy the same screen distance. When every panel rescales itself, an increase from 5 to 6 per 100 can look as large as an increase from 15 to 25.

![Six clinic panels with the same weeks and rate scale. Cedar rises after week 8. Bay shows a gap for a missing observation week.](media/weekly_multiples.png)

- Trace one clinic across weeks before comparing clinics. Cedar’s rise persists across several observations. That pattern and an isolated spike would lead to different questions.
- The missing point at Bay reports a gap in the feed. Keep an explicit missing week and break the line at that gap, or plot only points.
- Compare observed counts alongside the plotted rates. A visually extreme result with a tiny denominator is a different kind of evidence from a sustained pattern.

The first comparison used complete appointments as a descriptive group. If Elena wants to estimate a rate for **future, comparable appointments**, an interval can show how much precision she loses with a small denominator. For this exercise, each interval models appointments as independent binary observations with a common underlying rate within a clinic-week. Shared staff, repeated patients, seasonal changes, and incomplete reporting can violate that model. The interval cannot account for those sources of error.

| Same observed rate | Illustrative 95% Wilson interval | Reading |
| :--- | :--- | :--- |
| 2 of 10 (20%) | 6% to 51% | The observed proportion is compatible with a wide range under the model. |
| 20 of 100 (20%) | 13% to 29% | The same estimate has a narrower interval with more observations. |

Draw the point and both endpoints together. A **Wilson interval** for a proportion stays within 0% and 100%, including at zero observed events. The clinic's 18-per-100 review threshold is an operational reference. If the interval crosses 18, the model leaves both sides of the threshold plausible. Compare two sites using an interval for their difference, as in Week 10. The two separate intervals describe each site's estimate.

![A point and interval for each clinic in one complete week. The reference line is 18 per 100. A clinic with fewer observed appointments has a longer interval.](media/weekly_intervals.png)

### Reference Card: Show time and uncertainty

| Question | Mark or layout | Condition |
| :--- | :--- | :--- |
| Did one site change? | Points on a common calendar. Connect only adjacent observed weeks. | Preserve missing weeks. |
| Is a change larger at another site? | Small multiples with a shared domain. | Use the same units and time window. |
| How precise is one week’s estimate? | `mark_rule()` for endpoints and `mark_point()` for the estimate. | Label the method and interval level. The point and interval use the same observations. |
| Is this beyond the review threshold? | Reference rule at the program’s chosen value. | Explain why the line is there. |

### Code Snippet: Draw the interval endpoints

```python
intervals = alt.Chart(one_week).mark_rule().encode(
    x=alt.X("lower:Q", title="Unconfirmed per 100 observed"),
    x2="upper:Q",
    y=alt.Y("clinic:N", title=None),
)
```

## LIVE DEMO!!

[Open Demo 2 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/main/11/demo/02_compare_uncertainty.ipynb)

## Link a comparison to its evidence

Elena’s overview answers where to look. The next question needs detail: is Juniper’s high rate spread across weeks, or does one week dominate? Use one clinic selection to connect two views.

![Overview of clinic rates above a detail plot for Juniper. The detail plot shows the same appointment rate by week, with eight observed appointments highlighted as a low-coverage week.](media/linked_detail.png)

Use a labeled clinic dropdown. The overview stays visible, and the detail panel filters to the selected clinic. Give the detail panel the same rate scale each time the selection changes. Otherwise a flatter series can appear to swing more. Hover shows exact numerators and denominators. The annotation and notebook table show the coverage examples from Juniper and Bay without hover.

| What changes on selection? | What stays fixed? |
| :--- | :--- |
| The clinic in the weekly panel and the rows behind its marks. | The overview, week range, units, rate scale, and interpretation of missing observations. |

Write annotations from the observations you can verify. “Cedar rose after week 8” describes the pattern. “A reminder change caused the rise” needs a design that rules out alternative explanations. Staff can look for a logging or scheduling change around week 8. The report shows where to look. A study like the one in Week 10 can answer what an intervention changes.

### Reference Card: Connect overview and detail

| Altair operation | What it does | Check |
| :--- | :--- | :--- |
| `selection_point(fields=["clinic"], bind=...)` | Holds a selected clinic. | Supply an initial value and a visible dropdown label. |
| `.add_params(selected)` | Makes the selection available to the view. | Choose two clinics and observe a change. |
| `.transform_filter(selected)` | Filters detail rows to the choice. | Confirm the overview still shows all clinics. |
| `.save("review.html", inline=True)` | Saves an interactive HTML file with the required JavaScript embedded. | Open the saved file with network access off. |
| `.save("review.json")` | Saves the Vega-Lite specification, including embedded chart data if supplied inline. | Reload the file and inspect the mark, encoding, and dataset. |

### Code Snippet: Filter one view

```python
selected = alt.selection_point(
    fields=["clinic"], value=[{"clinic": "Juniper"}],
    bind=alt.binding_select(options=clinics, name="Clinic "),
)
detail = weekly_chart.transform_filter(selected)
review = (overview & detail).add_params(selected)
```

## LIVE DEMO!!!

[Open Demo 3 in Colab](https://colab.research.google.com/github/christopherseaman/datasci_223/blob/main/11/demo/03_linked_detail.ipynb)

[Altair’s guide to control bindings](https://altair-viz.github.io/user_guide/interactions/bindings_widgets.html) and [saving charts](https://altair-viz.github.io/user_guide/saving_charts.html) cover the optional arguments used in this block.

[Weekly assignment · The bookmobile hold shelf](https://github.com/christopherseaman/datasci_223/blob/main/11/assignment/README.md)
