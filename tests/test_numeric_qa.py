import json

from haystack import Document
from haystack.dataclasses import ChatMessage

import ragrag.numeric_qa as module


def service(monkeypatch, selection, limit=200000):
    pages = [
        {"page_id": "123456-2021:10", "report_id": "123456-2021", "page": 10, "rows": [
            {"type": "页眉", "text": "人民币千元"},
            {"type": "excel", "text": "项目 | 本期发生额 | 上期发生额"},
            {"type": "excel", "text": "营业收入 | 100 | 80"}]},
        {"page_id": "123456-2021:11", "report_id": "123456-2021", "page": 11, "rows": [
            {"type": "excel", "text": "营业成本 | 50 | 40"}]},
        {"page_id": "123456-2021:12", "report_id": "123456-2021", "page": 12, "rows": [
            {"type": "excel", "text": "其他收入 | 30 | 20"}]},
    ]

    class Retriever:
        last_trace = {"report_id": "123456-2021"}

        def __init__(self, **kwargs):
            pass

        def search(self, question):
            return [Document(id=pages[-1]["page_id"], content=pages[-1]["rows"][0]["text"],
                             meta={"page_id": pages[-1]["page_id"], "report_id": "123456-2021"})]

        def report_pages(self, report_id):
            return {page["page_id"]: page for page in pages}

        def close(self):
            pass

    calls = []

    def generate(generator, messages, **kwargs):
        request = json.loads(messages[-1].text)
        calls.append(request)
        return {"replies": [ChatMessage.from_assistant(json.dumps(selection), meta={"usage": {}})]}, []

    monkeypatch.setattr(module, "ArchiveRetriever", Retriever)
    monkeypatch.setattr(module, "provider_settings", lambda: {"LLM_MODEL": "test-model"})
    monkeypatch.setattr(module, "run_chat_budgeted", generate)
    monkeypatch.setattr(module, "record_usage", lambda receipt: None)
    runtime = module.NumericQA(aliases_path="unused", max_context_characters=limit)
    runtime.generator = object()
    return runtime, calls


def test_public_calculation_uses_visible_unit_and_complete_continuation(monkeypatch):
    selection = {"operation": "convert", "cells": [
        {"page_id": "123456-2021:12", "row": 0, "column": 1}], "target_unit": "元"}
    runtime, calls = service(monkeypatch, selection)
    answer = runtime.ask("示例公司2021年年报的其他收入折合多少元？")
    assert answer["value"] == "30000.00" and answer["currency"] == "CNY"
    assert answer["citations"] == ["123456-2021:10", "123456-2021:11", "123456-2021:12"]
    supplied = {page["page_id"]: page for page in calls[0]["evidence"]}
    assert supplied["123456-2021:10"]["rows"][0]["text"] == "人民币千元"
    assert "123456-2021:11" in supplied


def test_selected_page_outside_supplied_evidence_does_not_produce_a_number(monkeypatch):
    selection = {"operation": "lookup", "cells": [{"page_id": "123456-2021:99", "row": 0, "column": 1}]}
    runtime, _ = service(monkeypatch, selection)
    answer = runtime.ask("示例公司2021年其他收入是多少？")
    assert answer["status"] == "calculation_not_supported"
    assert answer["abstain"] and "value" not in answer and answer["citations"] == []


def test_context_limit_refuses_before_any_model_request(monkeypatch):
    runtime, calls = service(monkeypatch, {}, limit=10)
    answer = runtime.ask("示例公司2021年其他收入是多少？")
    assert answer["status"] == "evidence_too_large" and not calls


def test_auxiliary_source_cannot_supply_operands_for_an_explicitly_requested_page(monkeypatch):
    selection = {"operation": "lookup", "cells": [{"page_id": "123456-2021:10", "row": 2, "column": 1}]}
    runtime, calls = service(monkeypatch, selection)
    runtime.retriever.last_trace["retrieval_strategy"] = "explicit_physical_pdf_pages"
    answer = runtime.ask("示例公司2021年年报PDF第12页的金额")
    assert calls[0]["operand_page_ids"] == ["123456-2021:12"]
    assert answer["status"] == "calculation_not_supported" and "value" not in answer
    assert "explicitly requested" in answer["evidence_error"]


def test_optional_scope_proof_blocks_currency_valid_cell_without_scope_title(monkeypatch):
    selection = {"operation": "lookup", "cells": [{"page_id": "123456-2021:12", "row": 0, "column": 1}]}
    runtime, calls = service(monkeypatch, selection)
    runtime.verify_statement_scope = True
    answer = runtime.ask("示例公司2021年母公司财务报表其他收入是多少？")
    assert len(calls) == 1
    assert answer["status"] == "calculation_not_supported" and "value" not in answer
    assert answer["statement_scope"]["status"] == "missing_heading"


def test_scope_heading_has_its_own_visible_citation(monkeypatch):
    selection = {"operation": "lookup", "cells": [{"page_id": "123456-2021:12", "row": 0, "column": 1}]}
    runtime, _ = service(monkeypatch, selection)
    pages = runtime.retriever.report_pages("123456-2021")
    pages["123456-2021:9"] = {
        "page_id": "123456-2021:9", "report_id": "123456-2021", "page": 9,
        "rows": [{"type": "text", "text": "母公司利润表"}],
    }
    original_search = runtime.retriever.search
    runtime.retriever.report_pages = lambda _: pages
    runtime.retriever.search = lambda question: original_search(question) + [
        Document(id="123456-2021:9", content="母公司利润表",
                 meta={"page_id": "123456-2021:9", "report_id": "123456-2021"})]
    runtime.verify_statement_scope = True
    answer = runtime.ask("示例公司2021年母公司财务报表其他收入是多少？")
    assert answer["status"] == "calculated_from_source_cells"
    assert answer["statement_scope"]["status"] == "verified"
    assert "123456-2021:9" in answer["citations"]
    assert "[123456-2021:9]" in answer["answer"]


def test_indexed_request_preserves_empty_column_and_original_cell_calculation(monkeypatch):
    selection = {"operation": "lookup", "cells": [
        {"page_id": "123456-2021:12", "row": 0, "column": 2}]}
    runtime, calls = service(monkeypatch, selection)
    runtime.index_table_columns = True
    pages = runtime.retriever.report_pages("123456-2021")
    for page in pages.values():
        for row in page["rows"]:
            if row["type"] == "excel":
                pieces = row["text"].split("|")
                pieces.insert(1, "附注" if pieces[0].strip() == "项目" else "")
                row["text"] = "|".join(pieces)
    answer = runtime.ask("示例公司2021年其他收入是多少？")
    assert answer["status"] == "calculated_from_source_cells" and answer["value"] == "30.00"
    supplied = next(page for page in calls[0]["evidence"] if page["page_id"] == "123456-2021:12")
    assert supplied["rows"][0]["cells"] == {"0": "其他收入", "1": "", "2": "30", "3": "20"}
    assert answer["cells"][0]["column"] == 2
