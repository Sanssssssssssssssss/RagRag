import pytest
from haystack import Document

from ragrag.evidence import assemble_evidence
from ragrag.numeric_evidence import EvidenceCalculationError, calculate_from_evidence
from ragrag.table_context import annotate_table_context


def fixture():
    pages = [
        {"page_id": "123456-2021:10", "report_id": "123456-2021", "page": 10,
         "rows": [{"type": "text", "text": "单位：万元"},
                  {"type": "excel", "text": "项目 | 本期金额 | 上期金额"},
                  {"type": "excel", "text": "收入 | 100 | 80"}]},
        {"page_id": "123456-2021:11", "report_id": "123456-2021", "page": 11,
         "rows": [{"type": "excel", "text": "其他收入 | -30 | "}]},
    ]
    annotated = annotate_table_context(pages)[0]
    return {p["page_id"]: p for p in pages}, {p["page_id"]: p for p in annotated}


def document(pid, text):
    return Document(id=pid, content=text, meta={"page_id": pid, "report_id": pid.split(":")[0]})


def test_foreign_header_has_its_own_citation_and_exact_original_rows():
    raw, annotated = fixture()
    docs, receipt = assemble_evidence([document("123456-2021:11", "其他收入 | -30 | ")], raw, annotated)
    assert "其他收入 | -30 | " in docs[0].content
    assert "来源页 123456-2021:10" in docs[0].content
    assert docs[1].meta["page_id"] == "123456-2021:10"
    assert "单位：万元" in docs[1].content
    assert "-30" not in docs[1].content
    assert receipt["auxiliary_page_ids"] == ["123456-2021:10"]
    assert all(ref["applies_to"] == ["123456-2021:11"] for ref in receipt["source_rows"])


def test_existing_source_is_not_duplicated_and_hidden_source_row_is_exposed():
    raw, annotated = fixture()
    primary = [document("123456-2021:11", "其他收入 | -30 | "),
               document("123456-2021:10", "x" * 10001 + "\n单位：万元\n项目 | 本期金额 | 上期金额")]
    docs, receipt = assemble_evidence(primary, raw, annotated)
    assert len(docs) == 2 and not receipt["auxiliary_page_ids"]
    assert "单位：万元" in docs[1].content[:10000]
    assert docs[1].meta["context_enriched"]


def test_changed_source_is_rejected_instead_of_silently_inventing_evidence():
    raw, annotated = fixture()
    raw["123456-2021:10"]["rows"][0]["text"] = "单位：元"
    with pytest.raises(ValueError, match="source row changed"):
        assemble_evidence([document("123456-2021:11", "其他收入 | -30 | ")], raw, annotated)


def test_source_page_cap_is_explicit():
    raw, annotated = fixture()
    docs, receipt = assemble_evidence([document("123456-2021:11", "其他收入 | -30 | ")],
                                      raw, annotated, max_source_pages=0)
    assert len(docs) == 1
    assert receipt["omitted_sources"] == [{"page_id": "123456-2021:10", "reason": "source_page_cap"}]


def test_three_page_table_requires_the_visible_intermediate_page_for_arithmetic():
    raw, _ = fixture()
    raw["123456-2021:12"] = {
        "page_id": "123456-2021:12", "report_id": "123456-2021", "page": 12,
        "rows": [{"type": "excel", "text": "政府补助 | 500 | 400"}],
    }
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    docs = [document("123456-2021:12", "政府补助 | 500 | 400")]
    original, _ = assemble_evidence(docs, raw, annotated)
    plan = {"operation": "lookup", "cells": [{"page_id": "123456-2021:12", "row": 0, "column": 1}]}
    with pytest.raises(EvidenceCalculationError, match="intermediate"):
        calculate_from_evidence(plan, raw, annotated, [doc.meta["page_id"] for doc in original])
    complete, receipt = assemble_evidence(docs, raw, annotated, include_intermediate=True)
    assert receipt["intermediate_sources"] == [
        {"page_id": "123456-2021:11", "applies_to": ["123456-2021:12"]}]
    result = calculate_from_evidence(plan, raw, annotated, [doc.meta["page_id"] for doc in complete])
    assert result["value"] == "500.00" and result["unit"] == "万元"
    limited, receipt = assemble_evidence(docs, raw, annotated, include_intermediate=True, max_source_pages=1)
    assert receipt["omitted_sources"] == [
        {"page_id": "123456-2021:11", "reason": "intermediate_source_cap"}]
    with pytest.raises(EvidenceCalculationError, match="intermediate"):
        calculate_from_evidence(plan, raw, annotated, [doc.meta["page_id"] for doc in limited])
