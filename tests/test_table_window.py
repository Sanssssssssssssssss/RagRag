from ragrag.table_context import annotate_table_context
from ragrag.table_window import build_continuation_links, windowed_pages


def page(report, number, rows):
    return {"page_id": f"{report}:{number}", "report_id": report, "page": number,
            "rows": [{"type": kind, "text": text} for kind, text in rows]}


def test_same_width_continuation_can_be_added_after_protected_results():
    raw = [page("123456-2021", 10, [("excel", "项目 | 本期金额 | 上期金额"), ("excel", "收入 | 100 | 80")]),
           page("123456-2021", 11, [("excel", "政府补助 | 20 | 10")]),
           page("123456-2021", 12, [("excel", "其他收入 | 5 | 3")])]
    links = build_continuation_links(annotate_table_context(raw)[0])
    ranked, additions = windowed_pages(["123456-2021:10", "other", "third"], links,
                                       protected=2, anchors=1, max_neighbors=1)
    assert ranked == ["123456-2021:10", "other", "123456-2021:11", "third"]
    assert additions[0]["anchor"] == "123456-2021:10"
    assert not additions[0]["already_retrieved"]


def test_new_heading_and_different_reports_do_not_create_continuation_links():
    raw = [page("123456-2021", 10, [("excel", "项目 | 本期金额 | 上期金额"), ("excel", "收入 | 100 | 80")]),
           page("123456-2021", 11, [("text", "三、公司基本情况"), ("excel", "股东名称 | 持股数量"),
                                   ("excel", "甲公司 | 1000")]),
           page("654321-2021", 12, [("excel", "政府补助 | 20 | 10")])]
    links = build_continuation_links(annotate_table_context(raw)[0])
    assert not links


def test_promotion_is_unique_and_zero_neighbor_budget_is_identity():
    links = {"a": [{"page_id": "c", "distance": 1, "table_id": "table"}]}
    ranked, additions = windowed_pages(["a", "b", "c", "d"], links, protected=1, max_neighbors=1)
    assert ranked == ["a", "c", "b", "d"] and additions[0]["already_retrieved"]
    assert windowed_pages(["a", "b", "c"], links, max_neighbors=0) == (["a", "b", "c"], [])
