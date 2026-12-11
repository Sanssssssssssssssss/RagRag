import pytest

from ragrag.cleaning import build_chunks
from ragrag.metrics import answer_metrics, retrieval_metrics
from ragrag.prepare import parse_report
from ragrag.retrieval import resolve_report_scope


def metadata():
    return {"report_id": "600001-2021", "company": "甲公司", "company_full": "甲股份有限公司",
            "stock_code": "600001", "year": "2021", "filename": "report.txt"}


def test_cleaning_preserves_negative_numbers_units_and_page_provenance():
    page = {**metadata(), "page_id": "600001-2021:17", "page": 17, "rows": [
        {"type": "页眉", "text": "甲公司2021年度报告"},
        {"type": "excel", "text": "净利润 | -12,345.67 | 万元"},
        {"type": "text", "text": "本期亏损，不构成盈利。"},
        {"type": "页脚", "text": "17"},
    ]}
    config = {"clean": True, "chunk_chars": 300, "overlap": 0}
    chunks, audit = build_chunks([page], config)
    assert "-12,345.67" in chunks[0].content
    assert "万元" in chunks[0].content
    assert "不构成盈利" in chunks[0].content
    assert chunks[0].meta["page_number"] == 17
    assert chunks[0].meta["page_id"] == "600001-2021:17"
    assert audit["removed_rows"]["tagged_header_footer"] == 2
    assert [doc.id for doc in build_chunks([page], config)[0]] == [doc.id for doc in chunks]


def test_report_parser_never_executes_python_expressions(tmp_path):
    marker = tmp_path / "should-not-exist"
    malicious = f"__import__('pathlib').Path({str(marker)!r}).touch()"
    rows, audit = parse_report(malicious.encode(), metadata())
    assert rows == []
    assert audit["parse_error_lines"] == [1]
    assert not marker.exists()


def test_page_recall_deduplicates_and_is_not_single_hit():
    metrics = retrieval_metrics(["a", "a", "bad", "b"], ["a", "b", "c"], ks=(2, 3))
    assert metrics["hit@2"] == 1
    assert metrics["recall@2"] == pytest.approx(1 / 3)
    assert metrics["recall@3"] == pytest.approx(2 / 3)
    assert metrics["all_evidence@3"] == 0
    with pytest.raises(ValueError):
        retrieval_metrics(["a"], [])


def test_scope_requires_explicit_unambiguous_company_and_year():
    reports = {"600001-2021": metadata(), "600002-2021": {
        **metadata(), "report_id": "600002-2021", "stock_code": "600002",
        "company": "乙公司", "company_full": "乙股份有限公司",
    }}
    assert resolve_report_scope("甲公司2021年的营业收入？", reports) == "600001-2021"
    assert resolve_report_scope("2021年的营业收入？", reports) == ""
    assert resolve_report_scope("甲公司和乙公司2021年的营业收入？", reports) == ""
    assert resolve_report_scope("甲公司2020年和2021年的营业收入？", reports) == ""


def test_citations_compare_page_ids_not_text_overlap():
    result = answer_metrics("利润100万元", "利润100万元", ["wrong-page"], ["right-page"])
    assert result["character_f1"] == 1
    assert result["citation_page_precision"] == 0
    assert result["citation_page_recall"] == 0
