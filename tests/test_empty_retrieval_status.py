from types import SimpleNamespace

from ragrag.archive_qa import ArchiveQA
from ragrag.numeric_qa import NumericQA


def test_resolved_report_without_hits_does_not_request_company_again():
    retriever = SimpleNamespace(
        search=lambda _: [], last_trace={"report_id": "123456-2021", "status": "ok"})
    qa = ArchiveQA.__new__(ArchiveQA)
    numeric = NumericQA.__new__(NumericQA)
    qa.retriever = numeric.retriever = retriever
    answer = qa.ask("已指定公司年份的问题")
    calculation = numeric.ask("已指定公司年份的数值问题")
    assert answer["status"] == "insufficient_evidence"
    assert calculation["status"] == "calculation_not_supported"
    assert answer["abstain"] and calculation["abstain"]
    assert answer["usage"] == {}
