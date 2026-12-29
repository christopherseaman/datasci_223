"""Grade the saved case report using the frozen Red-Headed League passage."""

import json
from pathlib import Path


ARTIFACT = "case_report.json"
STYLE = {
    "first_half": (4399, 4.0327347124, 0.2539213458),
    "second_half": (4789, 4.1937774066, 0.2708289831),
    "full": (9188, 4.1166739225, 0.2092947323),
}
METRICS = {"word_count": 0, "mean_word_length": 0.005, "unique_fraction": 0.0005}
RANKINGS = {
    "closure": (("R16", 0.1529754629), ("R05", 0.1169312894), ("R09", 0.1156617986)),
    "work": (("R14", 0.1193648563),),
    "missing": (),
}
PASSAGE_IDS = {f"R{number:02d}" for number in range(1, 37)}
DATE_MATCHES = {
    "R06": ("April 27, 1890", 394, 408),
    "R16": ("October 9, 1890", 391, 406),
}
NOTICE = "THE RED-HEADED LEAGUE IS DISSOLVED. October 9, 1890."
CHECKS = (
    *(f"style: {metric}" for metric in METRICS),
    *(f"rankings: {query}" for query in RANKINGS),
    "dates: saved matches and offsets",
    "closure evidence: source and quote",
    "closure evidence: date matches the notice",
)


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _near(value, expected, tolerance=0):
    return type(value) in (int, float) and expected - tolerance <= value <= expected + tolerance


def _style_issue(style, metric, position, tolerance):
    for segment, expected in STYLE.items():
        value = _object(style.get(segment)).get(metric)
        if not _near(value, expected[position], tolerance):
            return f"Check style.{segment}.{metric} against the specified word pattern and passage split."
    return None


def _ranking_issue(hits, query, expected):
    if not isinstance(hits, list):
        return f"Save a list for rankings.{query}, using [] when no passages match."
    ids = [_text(_object(hit).get("source_id")) for hit in hits]
    if ids != [source_id for source_id, _ in expected]:
        return f"Check the positive matches and descending score order for rankings.{query}."
    for hit, (source_id, expected_score) in zip(hits, expected):
        if not _near(hit.get("score"), expected_score, 0.0005):
            return f"Check the TF-IDF cosine score for {source_id} in rankings.{query}."
    return None


def _date_issue(saved_dates, closure_hits):
    if not isinstance(saved_dates, dict) or not saved_dates:
        return "Save dates for each closure hit, including [] for a passage with no written dates."
    if isinstance(closure_hits, list):
        ids = {_text(_object(hit).get("source_id")) for hit in closure_hits}
        if set(saved_dates) != ids:
            return "Use the same passage IDs in dates and in rankings.closure."
    for source_id, matches in saved_dates.items():
        expected = DATE_MATCHES.get(source_id)
        if source_id not in PASSAGE_IDS or not isinstance(matches, list) or len(matches) != int(expected is not None):
            return f"Check the written date matches saved for passage {source_id}."
        if expected is not None:
            match = _object(matches[0])
            date, start, end = expected
            if _text(match.get("text")) != date or not _near(match.get("start"), start) or not _near(match.get("end"), end):
                return f"Check the date text and half-open character offsets for passage {source_id}."
    return None


def run_checks(submission_dir: Path) -> list[tuple[str, str | None]]:
    """Read the submitted JSON and return one diagnostic for every check."""
    root = Path(submission_dir).resolve()
    try:
        artifact = (root / ARTIFACT).resolve()
        if not artifact.is_relative_to(root):
            raise ValueError("artifact is outside the submission")
        report = json.loads(artifact.read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return [(name, f"{ARTIFACT} is missing. Run the report cell and commit the saved file.") for name in CHECKS]
    except (OSError, ValueError, RuntimeError):
        return [(name, f"{ARTIFACT} could not be read as JSON. Run the report cell again.") for name in CHECKS]
    if not isinstance(report, dict):
        return [(name, f"Save one JSON object in {ARTIFACT}.") for name in CHECKS]

    style = _object(report.get("style"))
    rankings = _object(report.get("rankings"))
    evidence = _object(report.get("closure_evidence"))
    source_id = _text(evidence.get("source_id"))
    quote = _text(evidence.get("quote"))
    date = _text(evidence.get("date"))
    closure_hits = rankings.get("closure")
    source_ids = [_text(_object(hit).get("source_id")) for hit in closure_hits] if isinstance(closure_hits, list) else []
    issues = [
        *(_style_issue(style, metric, index, tolerance) for index, (metric, tolerance) in enumerate(METRICS.items())),
        *(_ranking_issue(rankings.get(query), query, expected) for query, expected in RANKINGS.items()),
        _date_issue(report.get("dates"), closure_hits),
        None if source_id == "R16" and source_id in source_ids and quote in (NOTICE, f"“{NOTICE}”", f'"{NOTICE}"')
        else "Choose the closure hit containing the notice, then copy its exact announcement and date.",
        None if date == DATE_MATCHES["R16"][0] and date in quote
        else "Save the written date by itself in closure_evidence.date. It must match the notice you quoted.",
    ]
    return list(zip(CHECKS, issues))
