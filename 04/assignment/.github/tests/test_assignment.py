import hashlib
import json
import re
from pathlib import Path
from shutil import copy2

import nbformat
import pytest
from nbconvert.preprocessors import ExecutePreprocessor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[2]
STORY = ROOT / "red_headed_league.txt"
REPORT = "case_report.json"
SOURCE_SHA = "528b07177203b33b8cf75f3f825a3a2bde6153cf9de419ff3117a87c761c7338"
DATE_EXAMPLE = "A year: 1888. On June 5, 1921 and October 9, 1890."


@pytest.fixture(scope="module")
def submission(tmp_path_factory):
    assert hashlib.sha256(STORY.read_text(encoding="utf-8").encode()).hexdigest() == SOURCE_SHA, (
        "Use the supplied story unchanged."
    )
    saved_file = ROOT / REPORT
    assert saved_file.is_file(), "Run the completed notebook and submit case_report.json."

    workspace = tmp_path_factory.mktemp("book-report")
    copy2(STORY, workspace / STORY.name)
    notebook = nbformat.read(ROOT / "BOOK_REPORT.ipynb", as_version=4)
    notebook.cells.append(nbformat.v4.new_code_cell(f"""
import json as grader_json
from pathlib import Path as GraderPath

grader_archive = {{"B": "hazel tree", "Z": "green frog", "A": "hazel tree"}}
grader_examples = {{
    "style": measure_style("May may, O’Neil 19 café!"),
    "empty_style": measure_style("42 …"),
    "dates": find_dates({DATE_EXAMPLE!r}),
    "tie": rank_passages(grader_archive, "hazel tree", k=1),
    "match": rank_passages(grader_archive, "green frog"),
    "missing": rank_passages(grader_archive, "photovoltaic"),
}}
GraderPath("grader_examples.json").write_text(grader_json.dumps(grader_examples), encoding="utf-8")
"""))
    ExecutePreprocessor(timeout=120, kernel_name="python3").preprocess(
        notebook, {"metadata": {"path": str(workspace)}}
    )
    generated_file = workspace / REPORT
    assert generated_file.is_file(), "The notebook must generate case_report.json when run from the first cell."
    examples = json.loads((workspace / "grader_examples.json").read_text(encoding="utf-8"))
    generated = json.loads(generated_file.read_text(encoding="utf-8"))
    saved = json.loads(saved_file.read_text(encoding="utf-8"))
    return examples, generated, saved


def test_style_on_supplied_text(submission):
    examples, _, _ = submission
    assert examples["style"] == {
        "word_count": 4,
        "mean_word_length": 4,
        "unique_fraction": 0.75,
    }
    assert examples["empty_style"] == {"word_count": 0, "mean_word_length": 0, "unique_fraction": 0}


def test_date_offsets_on_supplied_text(submission):
    examples, _, _ = submission
    dates = examples["dates"]
    assert [item["text"] for item in dates] == ["June 5, 1921", "October 9, 1890"]
    assert [(item["start"], item["end"]) for item in dates] == [(17, 29), (34, 49)]
    assert all(DATE_EXAMPLE[item["start"]:item["end"]] == item["text"] for item in dates)


def test_ranking_on_supplied_corpus(submission):
    examples, _, _ = submission
    assert [hit["source_id"] for hit in examples["tie"]] == ["A"]
    assert [hit["source_id"] for hit in examples["match"]] == ["Z"]
    assert examples["match"][0]["score"] == pytest.approx(1)
    assert examples["missing"] == []


def test_report_style_and_rankings(submission):
    _, report, saved = submission
    text = STORY.read_text(encoding="utf-8")
    paragraphs = text.strip().split("\n\n")
    passages = [
        " ".join(" ".join(p.split()) for p in paragraphs[i:i + 6])
        for i in range(0, len(paragraphs), 6)
    ]
    midpoint = len(passages) // 2
    segments = {"first_half": passages[:midpoint], "second_half": passages[midpoint:], "full": passages}
    assert report["style"].keys() == saved["style"].keys() == segments.keys()
    for key, segment in segments.items():
        words = re.findall(r"[^\W\d_]+(?:[’'][^\W\d_]+)?", " ".join(segment).lower())
        for metrics in (report["style"][key], saved["style"][key]):
            assert metrics["word_count"] == len(words)
            assert metrics["mean_word_length"] == pytest.approx(sum(map(len, words)) / len(words))
            assert metrics["unique_fraction"] == pytest.approx(len(set(words)) / len(words))

    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(passages)
    queries = {
        "closure": "red headed league dissolved october",
        "work": "copy encyclopædia britannica",
        "missing": "defibrillator photovoltaic",
    }
    assert report["rankings"].keys() == saved["rankings"].keys() == queries.keys()
    for key, query in queries.items():
        scores = cosine_similarity(vectorizer.transform([query]), matrix)[0]
        positions = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        expected = [i for i in positions[:3] if scores[i] > 0]
        for actual in (report["rankings"][key], saved["rankings"][key]):
            assert [hit["source_id"] for hit in actual] == [f"R{i + 1:02}" for i in expected]
            assert [hit["score"] for hit in actual] == pytest.approx([scores[i] for i in expected])


def test_closure_evidence_supports_the_claim(submission):
    _, report, saved = submission
    evidence = report["closure_evidence"]
    assert evidence == saved["closure_evidence"], "Rerun the notebook to save your current closure evidence."
    paragraphs = STORY.read_text(encoding="utf-8").strip().split("\n\n")
    expected = "THE RED-HEADED LEAGUE IS DISSOLVED. October 9, 1890."
    index = next(i for i, paragraph in enumerate(paragraphs) if expected in " ".join(paragraph.split()))
    assert evidence["source_id"] == f"R{index // 6 + 1:02}"
    assert evidence["source_id"] in {hit["source_id"] for hit in report["rankings"]["closure"]}
    assert evidence["quote"].strip() in {expected, f"“{expected}”"}, "Quote the closure notice exactly."
    assert evidence["date"] == "October 9, 1890"
