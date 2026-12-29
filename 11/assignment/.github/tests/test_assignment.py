import csv
import json
import math
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
import vl_convert as vl


ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module", params=["provided", "small"])
def analysis(request, tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp(request.param)
    source = ROOT / "data/holds.csv"
    if request.param == "small":
        source = tmp_path / "holds.csv"
        with source.open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["hold_id", "route", "week", "collected"])
            values = {
                ("Workshop", 1): [0, 0, 1, 1, 1, ""],
                ("Workshop", 8): [0, 0, 1, 1, 1],
                ("Courtyard", 1): [0, ""],
                ("Courtyard", 3): [""],
                ("Courtyard", 8): [1] * 9,
                ("Fountain", 2): [1, 1, ""],
                ("Fountain", 8): [1, 1],
                ("Arcade", 2): [0] * 4 + [1] * 6,
            }
            for (route, week), pickups in values.items():
                for hold, pickup in enumerate(pickups):
                    writer.writerow([f"{route}-{week}-{hold}", route, week, pickup])

    expected = {}
    with source.open(newline="") as file:
        for hold in csv.DictReader(file):
            key = (hold["route"], int(hold["week"]))
            counts = expected.setdefault(key, [0, 0, 0])
            counts[0] += 1
            counts[1] += hold["collected"] in {"0", "1"}
            counts[2] += hold["collected"] == "0"

    output = tmp_path / "result"
    run = subprocess.run(
        [sys.executable, "assignment.py", str(source), str(output)],
        cwd=ROOT, capture_output=True, text=True, timeout=45,
    )
    assert run.returncode == 0, f"assignment.py could not analyze {request.param} data:\n{run.stderr}"
    return expected, output


def test_weekly_audit(analysis):
    expected, output = analysis
    rows = pd.read_csv(output / "route_weeks.csv").set_index(["route", "week"])
    assert rows.index.is_unique, "Write one row per route and week."
    assert set(rows.index) == set(expected), "Keep roster groups even when no outcomes were observed."
    for key, (eligible, observed, uncollected) in expected.items():
        row = rows.loc[key]
        assert row[["eligible", "observed", "uncollected", "missing"]].tolist() == [
            eligible, observed, uncollected, eligible - observed,
        ], f"Check hold counts for {key}."
        if observed:
            assert row["per_100"] == pytest.approx(100 * uncollected / observed, abs=0.01), f"Write the unrounded rate in per_100 for {key}."
        else:
            assert pd.isna(row["per_100"]), f"Leave the rate blank for {key}."


def test_pooled_rankings(analysis):
    expected, output = analysis
    pooled = {}
    for (route, _week), (_eligible, observed, uncollected) in expected.items():
        counts = pooled.setdefault(route, [0, 0])
        counts[0] += observed
        counts[1] += uncollected

    count_leader = min(pooled, key=lambda route: (-pooled[route][1], route))
    comparable = [route for route in pooled if pooled[route][0]]
    rate_leader = min(comparable, key=lambda route: (-pooled[route][1] / pooled[route][0], route))
    findings = json.loads((output / "rankings.json").read_text())
    assert findings["count_leader"] == count_leader, "Rank workload by pooled uncollected counts."
    assert findings["rate_leader"] == rate_leader, "Divide pooled route counts by pooled denominators."


def descendants(node, key="items"):
    yield node
    for child in node.get(key, []):
        yield from descendants(child, key)


def render_chart(spec):
    vega = vl.vegalite_to_vega(spec, vl_version="5.20")
    for mark in descendants(vega, "marks"):
        if mark.get("type") != "symbol":
            continue
        update = mark.get("encode", {}).get("update", {})
        tooltip = update.get("tooltip", {}).get("signal")
        assert tooltip, "Give each point a tooltip with Route and Observed."
        x_scale = json.dumps(update["x"]["scale"])
        y_scale = json.dumps(update["y"]["scale"])
        values = [
            f'({tooltip})["Route"]',
            f'({tooltip})["Observed"]',
            f'join(domain({x_scale}), ",")',
            f'join(domain({y_scale}), ",")',
            f'scale({x_scale}, domain({x_scale})[0]) + bandwidth({x_scale}) / 2',
            f'scale({x_scale}, peek(domain({x_scale}))) + bandwidth({x_scale}) / 2',
        ]
        # The scenegraph exports descriptions, so use that field to read each resolved tooltip and scale.
        update["description"] = {"signal": 'join([' + ", ".join(values) + '], "\\t")'}
    return vl.vega_to_scenegraph(vega, allowed_base_urls=[])["scenegraph"]


def plotted_series(group, panel=None, opacity=1):
    opacity *= group.get("opacity", 1)
    if "width" in group and "height" in group:
        panel = group

    if group.get("role") == "mark":
        assert group["marktype"] not in {"line", "trail", "area"}, "Leave weekly points unconnected."
        if group["marktype"] == "symbol":
            assert group.get("interactive", True), "Keep the point tooltips available."
            yield group.get("items", []), panel, opacity
            return

    for item in group.get("items", []):
        yield from plotted_series(item, panel, opacity)


def test_rendered_trends(analysis):
    expected, output = analysis
    spec = json.loads((output / "route_trends.json").read_text())
    scene = render_chart(spec)
    axis_titles = {"horizontal": set(), "vertical": set()}
    labeled_axes = set()
    for axis in descendants(scene):
        if axis.get("orient") in {"top", "bottom", "left", "right"}:
            direction = "horizontal" if axis["orient"] in {"top", "bottom"} else "vertical"
            for element in axis.get("items", []):
                labels = [
                    item["text"] for item in element.get("items", [])
                    if item.get("text") and item.get("opacity", 1) > 0
                ]
                if element.get("role") == "axis-title":
                    axis_titles[direction].update(
                        " ".join(label) if isinstance(label, list) else label for label in labels
                    )
                if element.get("role") == "axis-label" and labels:
                    labeled_axes.add(direction)
    assert axis_titles == {"horizontal": {"Week"}, "vertical": {"Uncollected per 100 observed"}}, (
        "Show and title the horizontal week axis and the vertical rate axis."
    )
    assert labeled_axes == axis_titles.keys(), "Show week and rate values on the axes."

    shown = set()
    panels = {}
    week_bounds = None
    for points, panel, opacity in plotted_series(scene):
        assert panel and panel["width"] and panel["height"], "Draw visible panels."
        panel_routes = panels.setdefault(id(panel), set())
        width, height = panel["width"], panel["height"]
        for point in points:
            route, tooltip_count, x_domain, y_domain, first, last = point["description"].split("\t")
            assert x_domain in {"1,8", "1,2,3,4,5,6,7,8"}, "Show weeks 1 to 8 on the horizontal scale."
            assert y_domain == "0,100", "Use a vertical rate scale from 0 to 100."
            x_start, x_end = float(first), float(last)
            assert x_end > x_start, "Show the weeks in chronological order."
            bounds = (x_start / width, x_end / width)
            if week_bounds is None:
                week_bounds = bounds
            assert bounds == pytest.approx(week_bounds), "Use the same week scale in each panel."
            week_position = 1 + 7 * (point["x"] - x_start) / (x_end - x_start)
            week = round(week_position)
            assert week_position == pytest.approx(week, abs=0.02), "Put each point at a whole week."
            key = route, week
            assert key in expected and expected[key][1], f"Leave unobserved weeks blank: {key}."
            assert key not in shown, f"Show one point for {key}."
            shown.add(key)
            panel_routes.add(route)

            _, observed, uncollected = expected[key]
            assert float(tooltip_count.replace(",", "") or "nan") == observed, (
                f"Show the observed denominator in the tooltip for {key}."
            )
            assert math.isclose(point["y"] / height, 1 - uncollected / observed, abs_tol=0.0001), (
                f"Plot the uncollected rate for {key}."
            )
            fill_visible = point.get("fill") not in {None, "none", "transparent"} and point.get("fillOpacity", 1) > 0
            stroke_visible = (
                point.get("stroke") not in {None, "none", "transparent"}
                and point.get("strokeOpacity", 1) > 0
                and point.get("strokeWidth", 1) > 0
            )
            assert point["size"] > 0 and opacity * point.get("opacity", 1) > 0 and (
                fill_visible or stroke_visible
            ), f"The point is hidden for {key}."

    visible = {key for key, (_, observed, _) in expected.items() if observed}
    assert shown == visible, "Plot every observed week and leave a gap for each unobserved week."
    assert len(panels) == len({route for route, _ in expected}) and all(
        len(routes) <= 1 for routes in panels.values()
    ), "Use one panel per route."
