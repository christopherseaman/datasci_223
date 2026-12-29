"""Grade the saved case file against the course's Moon Scoop ticket fixtures."""

import json
from pathlib import Path


ARTIFACT = "output/case_file.json"
SEARCHES = {
    "Q01": (("M05", 0.5643202130), ("M01", 0.2438063640), ("M06", 0.1492159826)),
    "Q02": (("M02", 0.6172917078),),
    "Q03": (),
}
SUPPORTED_ITEMS = {"M01": "moon scoop", "M02": "strawberry badge", "M05": "spare freezer key"}
UNSUPPORTED_REPLIES = {
    "M04": "the item and quote disagree",
    "M06": "the reply is unreadable as JSON",
    "M07": "the reply names a different source",
    "M08": "the quote does not say the item is missing",
}
SOURCE_IDS = {*SUPPORTED_ITEMS, "M03", *UNSUPPORTED_REPLIES}
CHECKS = (
    *(f"search: {query}" for query in SEARCHES),
    "review: one outcome per source",
    "review: supported items and quotes",
    "review: M03 abstention",
    *(f"review: {source_id} needs review" for source_id in UNSUPPORTED_REPLIES),
)


def _object(value) -> dict:
    return value if isinstance(value, dict) else {}


def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _search_issue(hits, query, expected):
    if not isinstance(hits, list):
        return f"Save a list for search.{query}, using [] when no tickets match."
    ids = [_text(_object(hit).get("source_id")) for hit in hits]
    if ids != [source_id for source_id, _ in expected]:
        return f"Check the positive matches and descending score order for search.{query}."
    for hit, (source_id, expected_score) in zip(hits, expected):
        score = hit.get("score")
        if type(score) not in (int, float) or not expected_score - 0.0005 <= score <= expected_score + 0.0005:
            return f"Check the TF-IDF cosine score for {source_id} in search.{query}."
    return None


def _accepted_issue(review):
    for source_id, item in SUPPORTED_ITEMS.items():
        record = review.get(source_id, {})
        if (_text(record.get("status")), _text(record.get("item")), _text(record.get("quote"))) != (
            "accepted", item, f"The {item} is missing."
        ):
            return f"Check the accepted item and its exact source sentence for {source_id}."
    return None


def _no_item_issue(entry, source_id, status, reason):
    if _text(entry.get("status")) == status and all(key in entry and entry[key] is None for key in ("item", "quote")):
        return None
    return f"Save {source_id} as {status} with null item and quote because {reason}."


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

    searches = _object(report.get("search"))
    outcomes = report.get("review")
    review = {}
    if isinstance(outcomes, list):
        for outcome in outcomes:
            record = _object(outcome)
            review.setdefault(_text(record.get("source_id")), record)
    coverage_ok = isinstance(outcomes, list) and len(outcomes) == len(SOURCE_IDS) and set(review) == SOURCE_IDS
    issues = [
        *(_search_issue(searches.get(query), query, expected) for query, expected in SEARCHES.items()),
        None if coverage_ok else "Save exactly one review outcome for each source, M01 through M08.",
        _accepted_issue(review),
        _no_item_issue(review.get("M03", {}), "M03", "abstain", "both fields in the source reply are null"),
        *(_no_item_issue(review.get(source_id, {}), source_id, "review", reason)
          for source_id, reason in UNSUPPORTED_REPLIES.items()),
    ]
    return list(zip(CHECKS, issues))
