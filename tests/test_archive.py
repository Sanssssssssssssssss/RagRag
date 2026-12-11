import json
import zipfile

import pytest

import ragrag.retrieval as retrieval_module
from ragrag.archive import (
    ArchiveRetriever,
    PageSelectionError,
    ReportArchive,
    ReportParseError,
    requested_pdf_pages,
)
from ragrag.artifacts import write_json


def make_archive(tmp_path, *, corrupt=False):
    path = tmp_path / "reports.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for code, company, amount in [("600001", "甲公司", "100.00"), ("600002", "乙公司", "200.00")]:
            filename = f"2022-04-01__{company}股份有限公司__{code}__{company}__2021年__年度报告.txt"
            rows = [{"page": 1, "type": "text", "inside": "单位：元"},
                    {"page": 1, "type": "excel", "inside": "['项目', '本期金额', '上期金额']"},
                    {"page": 1, "type": "excel", "inside": str(["营业收入", amount, "80.00"])}]
            text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
            if corrupt and code == "600001":
                text += "\nmalformed-source-record"
            archive.writestr(filename, text)
    return path


def test_explicit_pdf_comparison_keeps_both_nonadjacent_operand_pages():
    question = "2020年年报PDF第142页合并口径蚝油收入，与第173页母公司收入相差多少？"
    assert requested_pdf_pages(question) == [142, 173]
    assert requested_pdf_pages("比较PDF第142页与PDF第173页") == [142, 173]
    assert requested_pdf_pages("PDF第10至12页和第11页") == [10, 11, 12]


def test_pdf_page_selection_refuses_mixed_numbering_and_keeps_negation():
    assert requested_pdf_pages("不是PDF第10页，是PDF第11页") == [11]
    assert requested_pdf_pages("不要PDF第10页和第11页") == []
    assert requested_pdf_pages("第142页与第173页，第4季度") == []
    with pytest.raises(PageSelectionError, match="印刷"):
        requested_pdf_pages("PDF第142页，印刷第140页")
    with pytest.raises(PageSelectionError):
        requested_pdf_pages("PDF第1至8页和第10页")


def test_catalog_routes_from_question_and_refuses_ambiguous_scope(tmp_path):
    archive = ReportArchive(make_archive(tmp_path))
    try:
        assert archive.resolve("甲公司2021年营业收入是多少") == "600001-2021"
        assert archive.resolve("甲公司和乙公司2021年营业收入是多少") == ""
        assert archive.resolve("营业收入是多少") == ""
        pages, audit = archive.read("600001-2021")
        assert pages[0]["rows"][-1]["text"] == "营业收入 | 100.00 | 80.00"
        assert not audit["parse_error_lines"]
    finally:
        archive.close()


def test_lru_report_indexes_remain_bounded_and_never_mix_companies(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval_module, "ROOT", tmp_path)
    retriever = ArchiveRetriever(make_archive(tmp_path), candidate={"rerank": False}, max_loaded_reports=1)
    try:
        first = retriever.search("甲公司2021年营业收入是多少")
        assert first and all(doc.meta["report_id"] == "600001-2021" for doc in first)
        second = retriever.search("乙公司2021年营业收入是多少")
        assert second and all(doc.meta["report_id"] == "600002-2021" for doc in second)
        assert list(retriever.loaded) == ["600002-2021"]
        assert retriever.last_trace["loaded_reports"] == 1
        assert retriever.search("营业收入是多少") == []
        assert retriever.last_trace["status"] == "explicit_company_and_year_required"
    finally:
        retriever.close()


def test_malformed_report_is_rejected_without_silently_dropping_rows(tmp_path):
    archive = ReportArchive(make_archive(tmp_path, corrupt=True))
    try:
        with pytest.raises(ReportParseError, match="malformed"):
            archive.read("600001-2021")
    finally:
        archive.close()


def test_alias_catalog_version_and_report_source_are_verified(tmp_path):
    path = make_archive(tmp_path)
    archive = ReportArchive(path)
    _, audit = archive.read("600001-2021")
    manifest = {"archive_identity": archive.catalog_identity, "reports": {
        "600001-2021": {"source_sha256": audit["sha256"], "aliases": [{"alias": "甲旧名"}]}}}
    archive.close()
    aliases_path = tmp_path / "aliases.json"
    write_json(aliases_path, manifest)
    archive = ReportArchive(path, aliases_path=aliases_path)
    try:
        assert archive.resolve("甲旧名2021年收入") == "600001-2021"
        assert archive.read("600001-2021")[0]
        with pytest.raises(ReportParseError, match="hash"):
            archive.read("600002-2021")
    finally:
        archive.close()
    manifest["archive_identity"] = "another-archive"
    write_json(aliases_path, manifest)
    with pytest.raises(ValueError, match="another archive"):
        ReportArchive(path, aliases_path=aliases_path)


def test_explicit_pdf_page_uses_source_address_and_refuses_missing_page(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval_module, "ROOT", tmp_path)
    retriever = ArchiveRetriever(make_archive(tmp_path), candidate={"rerank": False}, honor_pdf_page=True)
    try:
        documents = retriever.search("甲公司2021年年报PDF第1页，请读取本期营业收入。")
        assert [doc.meta["page_id"] for doc in documents] == ["600001-2021:1"]
        assert retriever.last_trace["retrieval_strategy"] == "explicit_physical_pdf_pages"
        with pytest.raises(PageSelectionError, match="不存在"):
            retriever.search("甲公司2021年年报PDF第99页营业收入")
        assert requested_pdf_pages("2021年第4季度营业收入") == []
        assert requested_pdf_pages("不是PDF第10页，查营业收入") == []
        assert requested_pdf_pages("PDF第10至12页") == [10, 11, 12]
        with pytest.raises(PageSelectionError):
            requested_pdf_pages("PDF第0至1000000000页")
    finally:
        retriever.close()
