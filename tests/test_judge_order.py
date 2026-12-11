import runpy
import sys

from haystack.dataclasses import ChatMessage

from ragrag.settings import ROOT

sys.path.insert(0, str(ROOT / "scripts"))
module = runpy.run_path(str(ROOT / "scripts/audit_judge_order.py"))
ordered_case = module["ordered_case"]
review = runpy.run_path(str(ROOT / "scripts/judge_source_pairs.py"))["review_case"]


def test_swapped_labels_preserve_original_sources_and_answer_to_arm_mapping():
    case = {"id": "x/q", "stock_code": "x", "question": "收入？",
            "sources": [{"page_id": "x:1", "rows": [{"text": "收入 100 元"}]}],
            "answers": {"A": "100 元", "B": "100 万元"}}
    request, mapping = ordered_case(case, {"A": "control", "B": "candidate"}, "swapped", 1)
    assert request["question"] == case["question"] and request["sources"] == case["sources"]
    assert request["answers"] == {"A": "100 万元", "B": "100 元"}
    assert mapping == {"A": "candidate", "B": "control"}
    assert case["answers"]["A"] == "100 元"


def test_source_review_excludes_reference_labels_and_rejects_fabricated_quotes(monkeypatch):
    import json

    seen = []
    verdict = {"winner": "A", "reason": "test", "answers": {
        label: {"resolution": "answered", "supported": True, "reason": "test",
                "quotes": [{"page_id": "x:1", "row": 0, "quote": "收入 100 万元"}]}
        for label in ("A", "B")
    }}

    class FakeGenerator:
        def __init__(self, **_):
            pass

        def close(self):
            pass

    def generate(_, messages, **kwargs):
        seen.append(json.loads(messages[1].text))
        return {"replies": [ChatMessage.from_assistant(json.dumps(verdict), meta={"usage": {}})]}, []

    namespace = review.__globals__
    monkeypatch.setitem(namespace, "OpenAIChatGenerator", FakeGenerator)
    monkeypatch.setitem(namespace, "run_chat_budgeted", generate)
    monkeypatch.setitem(namespace, "record_usage", lambda _: None)
    result = review({
        "id": "x/q", "stock_code": "x", "question": "收入？", "reference_answer": "SECRET_LABEL",
        "sources": [{"page_id": "x:1", "rows": [{"text": "收入 100 元"}]}],
        "answers": {"A": "100 元", "B": "100 万元"},
    }, "source-only", {"LLM_MODEL": "test", "LLM_API_KEY": "test", "LLM_BASE_URL": "http://invalid"})
    assert set(seen[0]) == {"question", "sources", "answers"}
    assert "SECRET_LABEL" not in json.dumps(seen[0])
    assert len(result["invalid_quotes"]) == 2
