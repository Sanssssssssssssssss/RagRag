import pytest
from test_archive import make_archive

import ragrag.retrieval as retrieval_module
from ragrag.archive import ArchiveRetriever
from ragrag.archive_qa import ArchiveQA


class CaptureGenerator:
    def __init__(self):
        self.documents = None

    def answer(self, question, documents, **kwargs):
        self.documents = documents
        return {"answer": "captured", "abstain": False,
                "citations": [doc.meta["page_id"] for doc in documents]}


def service_for_archive(path):
    service = ArchiveQA.__new__(ArchiveQA)
    service.retriever = ArchiveRetriever(path, candidate={"rerank": False}, max_loaded_reports=1)
    service.generator = CaptureGenerator()
    return service


def test_comparison_survives_eviction_with_distinct_source_values(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval_module, "ROOT", tmp_path)
    service = service_for_archive(make_archive(tmp_path))
    try:
        answer = service.compare("比较两家公司的营业收入", ["600001-2021", "600002-2021"])
        assert answer["citations"] == ["600001-2021:1", "600002-2021:1"]
        documents = service.generator.documents
        assert "100.00" in documents[0].content and "200.00" not in documents[0].content
        assert "200.00" in documents[1].content and "100.00" not in documents[1].content
        assert len(service.retriever.loaded) == 1
    finally:
        service.retriever.close()


def test_comparison_refuses_missing_or_corrupt_report_before_generation(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval_module, "ROOT", tmp_path)
    service = service_for_archive(make_archive(tmp_path, corrupt=True))
    try:
        missing = service.compare("比较收入", ["600001-2021", "600003-2021"])
        assert missing["missing_report_ids"] == ["600003-2021"]
        corrupt = service.compare("比较收入", ["600001-2021", "600002-2021"])
        assert corrupt["status"] == "source_unavailable" and corrupt["abstain"]
        assert service.generator.documents is None
        with pytest.raises(ValueError, match="distinct"):
            service.compare("重复报告不应形成对照", ["600002-2021", "600002-2021"])
    finally:
        service.retriever.close()
