from haystack import Document

from ragrag.reranking import rerank_text


def test_late_table_value_is_shown_without_fabricating_or_splitting_amount():
    text = "示例2021年年度报告\n" + "无关的章节内容。" * 500 + "\n经营活动现金流量净额 -12,345,678.90 元\n"
    doc = Document(content=text, meta={"company": "示例", "company_full": "示例股份有限公司",
                                      "stock_code": "123456"})
    assert "-12,345,678.90" not in rerank_text(doc)
    window = rerank_text(doc, query="示例2021年经营活动现金流量净额是多少", mode="query_windows")
    assert "-12,345,678.90" in window
    assert len(window) <= 2200
    assert "经营活动现金流量净额" in window
