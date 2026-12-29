"""Check the bookmobile tables and the chart rendered from the saved specification."""

import csv
from fractions import Fraction
import json
import math
from pathlib import Path


TRUSTED = Path(__file__).resolve().with_name("trusted_holds.csv")
COUNT_FIELDS = ("eligible", "observed", "uncollected", "missing")
AUDIT_FIELDS = ("route", "week", *COUNT_FIELDS, "per_100")


def expected_weeks():
    weeks = {}
    with TRUSTED.open(newline="") as stream:
        for hold in csv.DictReader(stream):
            key = hold["route"], int(hold["week"])
            eligible, observed, uncollected = weeks.get(key, (0, 0, 0))
            weeks[key] = (eligible + 1, observed + (hold["collected"] in {"0", "1"}),
                          uncollected + (hold["collected"] == "0"))
    return weeks


def read_audit(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not set(AUDIT_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Include the columns {', '.join(AUDIT_FIELDS)}.")
        rows = {}
        for row in reader:
            week = float(row["week"])
            if not week.is_integer() or not 1 <= week <= 8 or not row["route"]:
                raise ValueError("Give each audit row a route and a whole week from 1 to 8.")
            key = row["route"], int(week)
            if key in rows:
                raise ValueError(f"Route {key[0]} has more than one row for week {key[1]}.")
            rows[key] = row
    if not rows:
        raise ValueError("Write the audit rows for the supplied release.")
    return rows


def read_counts(row):
    counts = tuple(float(row[field]) for field in COUNT_FIELDS)
    for field, value in zip(COUNT_FIELDS, counts):
        if not value.is_integer() or value < 0:
            raise ValueError(f"Write {field} as a nonnegative whole count.")
    return tuple(map(int, counts))


def submitted_counts(path):
    try:
        weeks = {}
        for key, row in read_audit(path).items():
            eligible, observed, uncollected, missing = read_counts(row)
            if not 0 <= uncollected <= observed <= eligible or missing != eligible - observed:
                return None
            weeks[key] = eligible, observed, uncollected
        return weeks
    except (OSError, ValueError, csv.Error, TypeError):
        return None


def check_counts(path, expected):
    rows = read_audit(path)
    missing = expected.keys() - rows.keys()
    extra = rows.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"Keep every roster route and week. Found {len(missing)} missing and {len(extra)} extra rows.")
    for key, row in rows.items():
        eligible, observed, uncollected = expected[key]
        wanted = (eligible, observed, uncollected, eligible - observed)
        for field, actual, want in zip(COUNT_FIELDS, read_counts(row), wanted):
            if actual != want:
                raise ValueError(f"{key[0]} week {key[1]} needs {field} = {want}. Found {actual}.")


def check_rates(path, expected):
    rows = read_audit(path)
    student = submitted_counts(path) or {}
    checked = 0
    for key, row in rows.items():
        if key not in expected:
            continue
        value = row["per_100"].strip()
        candidates = [expected[key], student.get(key, expected[key])]
        allowed = [100 * misses / observed if observed else None for _, observed, misses in candidates]
        actual = float(value) if value else None
        if not any(actual is None if want is None else actual is not None and math.isclose(actual, want, abs_tol=0.01)
                   for want in allowed):
            message = "Leave per_100 blank when nothing was observed." if allowed[0] is None else (
                f"Write per_100 as 100 times uncollected divided by observed. Expected about {allowed[0]:.4f}."
            )
            raise ValueError(f"{key[0]} week {key[1]}. {message}")
        checked += 1
    if not checked:
        raise ValueError("Write rates for route-weeks in the supplied release.")


def pooled_leaders(weeks):
    pooled = {}
    for (route, _), (_, observed, uncollected) in weeks.items():
        total_observed, total_uncollected = pooled.get(route, (0, 0))
        pooled[route] = total_observed + observed, total_uncollected + uncollected
    comparable = [route for route, (observed, _) in pooled.items() if observed]
    return {
        "count_leader": min(pooled, key=lambda route: (-pooled[route][1], route)),
        "rate_leader": min(comparable, key=lambda route: (-Fraction(pooled[route][1], pooled[route][0]), route),
                           default=None),
    }


def read_json(path):
    parsed = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(parsed, dict):
        raise ValueError("Write a JSON object.")
    return parsed


def check_leader(path, field, expected, submitted):
    leader = read_json(path).get(field)
    if not isinstance(leader, str) or leader not in (expected[field], submitted[field]):
        raise ValueError(f"Expected {field} to name {expected[field]}. Pool route counts, then break ties alphabetically.")


def descendants(node, key):
    yield node
    for child in node.get(key, []):
        yield from descendants(child, key)


def render_chart(spec):
    import vl_convert as vl

    try:
        vega = vl.vegalite_to_vega(spec, vl_version="5.20")
        for mark in descendants(vega, "marks"):
            if mark.get("type") != "symbol":
                continue
            update = mark.get("encode", {}).get("update", {})
            tooltip = update.get("tooltip", {}).get("signal")
            if not tooltip:
                raise ValueError("Give each point a tooltip with Route and Observed.")
            x_scale = json.dumps(update["x"]["scale"])
            y_scale = json.dumps(update["y"]["scale"])
            # Read the actual chart tooltip and scale after Vega evaluates the encodings.
            fields = [f'({tooltip})["Route"]', f'({tooltip})["Observed"]',
                      f'join(domain({x_scale}), ",")', f'join(domain({y_scale}), ",")',
                      f'scale({x_scale}, domain({x_scale})[0]) + bandwidth({x_scale}) / 2',
                      f'scale({x_scale}, peek(domain({x_scale}))) + bandwidth({x_scale}) / 2']
            update["description"] = {"signal": 'join([' + ", ".join(fields) + '], "\\t")'}
        return vl.vega_to_scenegraph(vega, allowed_base_urls=[])["scenegraph"]
    except (KeyError, TypeError, RuntimeError) as error:
        raise ValueError("The Vega-Lite chart needs embedded data and numeric week and rate positions.") from error


def plotted_series(group, panel=None, opacity=1):
    opacity *= group.get("opacity", 1)
    if "width" in group and "height" in group:
        panel = group
    if group.get("role") == "mark":
        if group["marktype"] in {"line", "trail", "area"}:
            raise ValueError("Leave the weekly points unconnected.")
        if group["marktype"] == "symbol":
            if not group.get("interactive", True):
                raise ValueError("Keep the Route and Observed tooltips available.")
            yield group.get("items", []), panel, opacity
            return
    for item in group.get("items", []):
        yield from plotted_series(item, panel, opacity)


def check_axes(scene):
    titles = {"horizontal": set(), "vertical": set()}
    labeled = set()
    for axis in descendants(scene, "items"):
        orientation = axis.get("orient")
        if orientation not in {"top", "bottom", "left", "right"}:
            continue
        direction = "horizontal" if orientation in {"top", "bottom"} else "vertical"
        for element in axis.get("items", []):
            labels = [item["text"] for item in element.get("items", [])
                      if item.get("text") and item.get("opacity", 1) > 0]
            if element.get("role") == "axis-title":
                titles[direction].update(" ".join(label) if isinstance(label, list) else label for label in labels)
            if element.get("role") == "axis-label" and labels:
                labeled.add(direction)
    if titles != {"horizontal": {"Week"}, "vertical": {"Uncollected per 100 observed"}} or len(labeled) != 2:
        raise ValueError("Show both sets of tick labels and title the axes Week and Uncollected per 100 observed.")


def read_points(scene):
    shown = {}
    panels = {}
    shared_bounds = None
    for points, panel, opacity in plotted_series(scene):
        if not panel or not panel["width"] or not panel["height"]:
            raise ValueError("Draw each route in a visible panel.")
        panel_routes = panels.setdefault(id(panel), set())
        for point in points:
            description = point.get("description", "").split("\t")
            if len(description) != 6 or not description[0] or not description[1]:
                raise ValueError("Give each point a tooltip with Route and Observed.")
            route, denominator, x_domain, y_domain, first, last = description
            if x_domain not in {"1,8", "1,2,3,4,5,6,7,8"} or y_domain != "0,100":
                raise ValueError("Use week 1 to 8 and rate 0 to 100 in every panel.")
            start, end = float(first), float(last)
            if end <= start:
                raise ValueError("Show the weeks in chronological order.")
            bounds = (start / panel["width"], end / panel["width"])
            if shared_bounds is None:
                shared_bounds = bounds
            if any(not math.isclose(got, want, abs_tol=1e-6) for got, want in zip(bounds, shared_bounds)):
                raise ValueError("Use the same horizontal scale in each panel.")
            week_position = 1 + 7 * (point["x"] - start) / (end - start)
            week = round(week_position)
            if not math.isclose(week_position, week, abs_tol=0.02):
                raise ValueError("Put each point at the position for its actual week.")
            key = route, week
            if key in shown:
                raise ValueError(f"Show one point for {route} week {week}.")
            fill = point.get("fill") not in (None, "none", "transparent") and point.get("fillOpacity", 1) > 0
            stroke = (point.get("stroke") not in (None, "none", "transparent")
                      and point.get("strokeOpacity", 1) > 0 and point.get("strokeWidth", 1) > 0)
            if point.get("size", 0) <= 0 or opacity * point.get("opacity", 1) <= 0 or not (fill or stroke):
                raise ValueError(f"Show a visible point for {route} week {week}.")
            shown[key] = float(denominator.replace(",", "")), 1 - point["y"] / panel["height"]
            panel_routes.add(route)
    if any(len(routes) > 1 for routes in panels.values()) or len(panels) != len({route for route, _ in shown}):
        raise ValueError("Use one panel per route.")
    return shown


def compare_points(shown, expected):
    if shown.keys() != expected.keys():
        return "Show every observed route-week and leave unobserved weeks blank."
    for (route, week), (denominator, rate) in shown.items():
        observed, expected_rate = expected[route, week]
        if denominator != observed:
            return f"Show {observed} as Observed in the tooltip for {route} week {week}."
        if not math.isclose(rate, expected_rate, abs_tol=0.0001):
            return f"Plot the uncollected rate for {route} week {week} at its correct height."
    return None


def audit_points(audit, counts):
    if not counts:
        return {}
    try:
        rates = read_audit(audit)
        points = {key: (observed, float(rates[key]["per_100"]) / 100)
                  for key, (_, observed, _) in counts.items() if observed}
    except (OSError, ValueError, csv.Error, TypeError):
        return {}
    return points if all(0 <= rate <= 1 for _, rate in points.values()) else {}


def check_chart(path, expected, submitted, audit):
    scene = render_chart(read_json(path))
    check_axes(scene)
    shown = read_points(scene)
    canonical = {key: (observed, misses / observed)
                 for key, (_, observed, misses) in expected.items() if observed}
    problem = compare_points(shown, canonical)
    reported = audit_points(audit, submitted)
    if problem and (not reported or compare_points(shown, reported)):
        raise ValueError(problem)


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    """Return one diagnostic per check in handout order."""
    submission_dir = Path(submission_dir)
    root = submission_dir / "output"
    audit = root / "route_weeks.csv"
    rankings = root / "rankings.json"
    chart = root / "route_trends.json"
    expected = expected_weeks()
    submitted = submitted_counts(audit)
    leaders = pooled_leaders(expected)
    submitted_leaders = pooled_leaders(submitted) if submitted else leaders
    results = []

    for name, path, action, args in (
        ("weekly audit: roster groups and counts", audit, check_counts, (expected,)),
        ("weekly audit: rates and unobserved weeks", audit, check_rates, (expected,)),
        ("pooled rankings: workload leader", rankings, check_leader, ("count_leader", leaders, submitted_leaders)),
        ("pooled rankings: frequency leader", rankings, check_leader, ("rate_leader", leaders, submitted_leaders)),
        ("weekly chart: panels, scales, points and tooltips", chart, check_chart, (expected, submitted, audit)),
    ):
        try:
            action(path, *args)
        except FileNotFoundError:
            results.append((name, f"Save {path.relative_to(submission_dir)} before running the checker."))
        except (OSError, ValueError, csv.Error, OverflowError, TypeError, KeyError) as error:
            results.append((name, f"{path.relative_to(submission_dir)}: {error}"))
        else:
            results.append((name, None))
    return results
