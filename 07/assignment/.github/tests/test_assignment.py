import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def submission(tmp_path, monkeypatch):
    fixtures = ROOT / "tickets.json"
    (tmp_path / "tickets.json").write_text(fixtures.read_text())
    monkeypatch.chdir(tmp_path)
    notebook = json.loads((ROOT / "assignment.ipynb").read_text())
    namespace = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.lstrip().startswith("%pip install "):
            continue
        exec(source, namespace)
    return namespace, json.loads(Path("output/case_file.json").read_text())


def test_case_file(submission):
    _, report = submission
    committed = json.loads((ROOT / "output/case_file.json").read_text())
    assert committed["review"] == report["review"]
    search = report["search"]
    assert committed["search"].keys() == search.keys()
    for query, hits in search.items():
        saved_hits = committed["search"][query]
        assert [hit["source_id"] for hit in saved_hits] == [hit["source_id"] for hit in hits]
        assert [hit["score"] for hit in saved_hits] == pytest.approx([hit["score"] for hit in hits])
    assert set(search) == {"Q01", "Q02", "Q03"}
    assert [hit["source_id"] for hit in search["Q01"]] == ["M05", "M01", "M06"]
    assert [hit["source_id"] for hit in search["Q02"]] == ["M02"]
    assert all(0 < hit["score"] <= 1.0 + 1e-10 for hits in search.values() for hit in hits)
    assert search["Q03"] == []
    assert [
        (entry["source_id"], entry["status"], entry["item"])
        for entry in report["review"]
    ] == [
        ("M01", "accepted", "moon scoop"),
        ("M02", "accepted", "strawberry badge"),
        ("M03", "abstain", None),
        ("M04", "review", None),
        ("M05", "accepted", "spare freezer key"),
        ("M06", "review", None),
        ("M07", "review", None),
        ("M08", "review", None),
    ]
    assert report["review"][0]["quote"] == "The moon scoop is missing."
    assert report["review"][3]["quote"] is None


def test_ranking_uses_input_and_limit(submission):
    namespace, _ = submission
    tickets = [
        {"id": "F03", "text": "green hat"},
        {"id": "F02", "text": "orange hat"},
        {"id": "F01", "text": "orange hat"},
    ]
    ranks = namespace["rank_tickets"](tickets, "orange hat", k=2)
    assert [hit["source_id"] for hit in ranks] == ["F01", "F02"]
    assert all(hit["score"] == pytest.approx(1.0) for hit in ranks)
    assert namespace["rank_tickets"](tickets, "orbital mechanics") == []
    green = namespace["rank_tickets"](list(reversed(tickets)), "green", k=1)
    assert green[0]["source_id"] == "F03"
    assert 0 < green[0]["score"] < 1


@pytest.mark.parametrize(
    "source_id,item,quote,status",
    [
        ("F09", "silver spoon", "The silver spoon is missing.", "accepted"),
        ("F09", None, None, "abstain"),
        ("F08", "silver spoon", "The silver spoon is missing.", "review"),
        ("F09", "spoon", "The silver spoon is missing.", "review"),
        ("F09", "gold spoon", "The gold spoon is missing.", "review"),
        ("F09", False, "The silver spoon is missing.", "review"),
        ("F09", None, "The silver spoon is missing.", "review"),
    ],
)
def test_review_checks_the_supplied_source(submission, source_id, item, quote, status):
    namespace, _ = submission
    ticket = {"id": "F09", "text": "The silver spoon is missing. Mina checked the drawer."}
    raw = json.dumps({"source_id": source_id, "item": item, "quote": quote})
    result = namespace["review_reply"](ticket, raw)
    assert result == {
        "source_id": ticket["id"],
        "status": status,
        "item": item if status == "accepted" else None,
        "quote": quote if status == "accepted" else None,
    }


def test_quote_must_be_a_whole_sentence(submission):
    namespace, _ = submission
    ticket = {
        "id": "F09",
        "text": "The form uses this example: The silver spoon is missing. No spoon is missing.",
    }
    raw = json.dumps({"source_id": "F09", "item": "silver spoon", "quote": "The silver spoon is missing."})
    assert namespace["review_reply"](ticket, raw) == {
        "source_id": "F09", "status": "review", "item": None, "quote": None,
    }
