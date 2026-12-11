import json
import runpy

import pytest

from ragrag.settings import ROOT


@pytest.fixture
def resume(tmp_path, monkeypatch):
    functions = runpy.run_path(str(ROOT / "scripts/experiment_resume.py"))
    function = functions["preserved_results"]
    monkeypatch.setitem(function.__globals__, "ROOT", tmp_path)
    prior = tmp_path / "runs" / "prior"
    prior.mkdir(parents=True)
    (prior / "commitment.json").write_text(json.dumps({"model": "fixed", "case_hash": "same"}))
    return function, prior


def test_resume_retains_wrong_answers_and_nonretryable_errors(resume):
    function, prior = resume
    rows = [
        {"id": "wrong", "verified_correct": False, "answer": "wrong"},
        {"id": "filtered", "error": "ContentFilterFinishReasonError"},
        {"id": "length", "error": "LengthFinishReasonError"},
        {"id": "limited", "error": "RateLimitError"},
    ]
    (prior / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    kept, receipt = function("runs/prior", {"model": "fixed", "case_hash": "same"}, ["answers.jsonl"], ["id"])
    assert kept == {(row["id"],): row for row in rows[:3]}
    assert receipt["rate_limit_records_to_retry"] == 1
    assert receipt["preserved_records"] == 3


def test_resume_refuses_changed_prompt_or_foreign_job(resume):
    function, prior = resume
    (prior / "answers.jsonl").write_text('{"id":"foreign"}\n')
    with pytest.raises(ValueError, match="identity changed"):
        function("runs/prior", {"model": "other"}, ["answers.jsonl"], ["id"])
    with pytest.raises(ValueError, match="outside the declared"):
        function("runs/prior", {"model": "fixed"}, ["answers.jsonl"], ["id"], allowed_keys={("valid",)})


def test_interrupted_tail_is_receipted_but_completed_corruption_is_not_hidden(resume):
    function, prior = resume
    path = prior / "answers.jsonl"
    path.write_bytes(b'{"id":"ok"}\n{"id":"unfinished')
    kept, receipt = function("runs/prior", {"model": "fixed"}, ["answers.jsonl"], ["id"])
    assert kept == {("ok",): {"id": "ok"}}
    assert receipt["incomplete_final_lines"][0]["line"] == 2
    path.write_bytes(b'{"id":"ok"}\n{"id":"unfinished\n')
    with pytest.raises(ValueError, match="Malformed completed"):
        function("runs/prior", {"model": "fixed"}, ["answers.jsonl"], ["id"])


def test_duplicate_outcomes_cannot_choose_the_better_attempt(resume):
    function, prior = resume
    (prior / "answers.jsonl").write_text(
        '{"id":"same","error":"RateLimitError"}\n{"id":"same","answer":"later"}\n')
    with pytest.raises(ValueError, match="Duplicate"):
        function("runs/prior", {"model": "fixed"}, ["answers.jsonl"], ["id"])


def test_resume_review_uses_exact_original_requests_and_rejects_changed_source(tmp_path, monkeypatch):
    from ragrag.artifacts import fingerprint

    functions = runpy.run_path(str(ROOT / "scripts/experiment_resume.py"))
    function = functions["original_review_cases"]
    monkeypatch.setitem(function.__globals__, "ROOT", tmp_path)
    root = tmp_path / "runs" / "prior"
    root.mkdir(parents=True)
    old = [{"id": "one", "sources": [{"page_id": "p1", "rows": [{"text": "100"}]}]}]
    (root / "commitment.json").write_text(json.dumps({"case_hash": fingerprint(old)}))
    (root / "cases.jsonl").write_text(json.dumps(old[0]) + "\n")
    new = json.loads(json.dumps(old))
    new[0]["sources"][0]["extraction"] = {"method": "archive_text"}
    restored, receipt = function("runs/prior", new)
    assert restored == old and receipt["added_source_metadata_omitted"] == 1
    new[0]["sources"][0]["rows"][0]["text"] = "1000"
    with pytest.raises(ValueError, match="source text changed"):
        function("runs/prior", new)
