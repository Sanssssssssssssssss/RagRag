from haystack import Document

from ragrag.advanced import MultiStageRetriever, strip_entities
from ragrag.reranking import rerank_text
from ragrag.structure import annotate_pages, page_rank_fusion, structured_chunks


def page(number, rows):
    return {"page_id": f"123456-2021:{number}", "report_id": "123456-2021", "page": number,
            "company": "甲科技", "company_full": "甲科技股份有限公司", "year": "2021",
            "stock_code": "123456", "rows": [{"type": kind, "text": text} for kind, text in rows]}


def test_parent_scope_and_table_header_survive_a_page_boundary():
    pages = [page(10, [("text", "十七、母公司财务报表主要项目注释"),
                       ("text", "单位：万元"), ("excel", "项目 | 本期 | 上期")]),
             page(11, [("excel", "经销收入 | -125.25 | 100.00")])]
    documents, annotated, _ = structured_chunks(pages)
    target = next(doc for doc in documents if "-125.25" in doc.content)
    assert target.meta["reporting_scope"] == "parent"
    assert "母公司" in target.content and "万元" in target.content
    assert "项目 | 本期 | 上期" in target.content
    assert target.meta["page_id"] == "123456-2021:11"
    assert annotated[1]["rows"][0]["section_path"].startswith("十七")


def test_section_boundary_does_not_leak_parent_scope_into_supplementary_information():
    pages = [page(10, [("text", "十七、母公司财务报表主要项目注释")]),
             page(11, [("text", "十八、补充资料"), ("text", "每股收益为1.23元。")])]
    assert annotate_pages(pages)[1]["reporting_scope"] == "unspecified"


def test_page_fusion_does_not_reward_duplicate_chunks_on_one_page():
    parents = {key: Document(id=key, content=key, meta={"page_id": key}) for key in ("a", "b")}
    branch = [Document(id=f"a-{i}", content=str(i), meta={"page_id": "a"}) for i in range(10)]
    branch.append(Document(id="b-1", content="useful", meta={"page_id": "b"}))
    result = page_rank_fusion([branch], parents, top_k=2)
    assert [doc.id for doc in result] == ["a", "b"]
    assert result[0].score == 1 / 31
    assert result[1].score == 1 / 32


def test_reranker_keeps_retrieved_snippet_at_end_of_a_long_page():
    doc = Document(content="无关背景" * 2000, meta={"retrieval_snippets": ["经销收入为1,103,336.66元。"]})
    assert "1,103,336.66" in rerank_text(doc)
    assert len(rerank_text(doc)) <= 2200


def test_entity_stripping_keeps_financial_conditions():
    meta = page(1, [])
    text = strip_entities("甲科技：甲科技2021年归属于母公司净利润同比增长多少？", meta)
    assert text == "归属于母公司净利润同比增长多少"


def test_real_haystack_page_pipeline_filters_wrong_company_before_fusion():
    first = page(1, [("text", "营业收入"), ("excel", "项目 | 2021年 | 2020年"),
                     ("excel", "营业收入 | 100万元 | 80万元")])
    other = {**page(1, [("text", "营业收入"), ("excel", "营业收入 | 999万元 | 888万元")]),
             "page_id": "654321-2021:1", "report_id": "654321-2021", "company": "乙科技",
             "company_full": "乙科技股份有限公司", "stock_code": "654321"}
    documents, annotated, _ = structured_chunks([first, other])
    system = MultiStageRetriever(
        documents, annotated, {"child_method": "bm25", "pool_size": 10},
        {"retrieval_top_k": 10, "embedding_dimensions": 2}, None,
    )
    try:
        result = system.search("甲科技2021年营业收入多少？")
        assert result and {doc.meta["report_id"] for doc in result} == {"123456-2021"}
        assert "100万元" in result[0].content
        assert system.last_trace["report_id"] == "123456-2021"
    finally:
        system.close()


def test_spaced_company_is_removed_before_content_retrieval():
    metadata = {"company_full": "上海示例股份有限公司", "company": "上海示例", "stock_code": "600001"}
    assert strip_entities("上 海 示 例2021年营业收入", metadata) == "营业收入"
    assert strip_entities("600001 2021年 -1,001.25 元", metadata) == "-1,001.25 元"
