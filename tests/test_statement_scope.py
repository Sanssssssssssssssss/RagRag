from ragrag.statement_scope import (
    audit_statement_scope,
    requested_statement_scope,
    statement_context_pages,
    statement_scope_ranges,
)


def sources():
    return {
        "123456-2021:10": {
            "page_id": "123456-2021:10", "report_id": "123456-2021", "page": 10,
            "rows": [{"type": "text", "text": "3、合并现金流量表"},
                     {"type": "excel", "text": "项目 | 2021年度 | 2020年度"}]},
        "123456-2021:11": {
            "page_id": "123456-2021:11", "report_id": "123456-2021", "page": 11,
            "rows": [{"type": "excel", "text": "现金净增加额 | 10 | 8"},
                     {"type": "text", "text": "4、母公司现金流量表"},
                     {"type": "excel", "text": "项目 | 2021年度 | 2020年度"},
                     {"type": "excel", "text": "现金净增加额 | 100 | 80"}]},
    }


def audit(raw, row, allowed=None):
    return audit_statement_scope("示例2021年母公司财务报表现金净增加额是多少？",
                                 [{"page_id": "123456-2021:11", "row": row, "column": 1}],
                                 raw, list(raw) if allowed is None else allowed)


def test_exact_statement_scope_catches_same_label_wrong_amount_and_later_title():
    raw = sources()
    assert audit(raw, 0)["status"] == "scope_mismatch"
    result = audit(raw, 3)
    assert result["status"] == "verified"
    assert result["operands"][0]["witness"]["row"] == 1
    assert result["operands"][0]["witness"]["raw_text"] == "4、母公司现金流量表"


def test_missing_source_and_intervening_notes_cannot_prove_scope():
    raw = sources()
    raw["123456-2021:10"]["rows"][0]["text"] = "母公司现金流量表"
    assert audit(raw, 0, ["123456-2021:11"])["status"] == "missing_visible_pages"
    raw["123456-2021:10"]["rows"].append({"type": "text", "text": "七、财务报表附注"})
    assert audit(raw, 0)["status"] == "missing_heading"
    raw["123456-2021:10"]["rows"][0]["text"] = "请参见母公司现金流量表"
    raw["123456-2021:10"]["rows"].pop()
    assert audit(raw, 0)["status"] == "missing_heading"


def test_unknown_mixed_request_and_ocr_do_not_gain_verified_scope():
    assert requested_statement_scope("合并营业收入与营业成本两个项目") is None
    assert requested_statement_scope("比较母公司报表与合并报表") == "ambiguous"
    raw = sources()
    raw["123456-2021:11"]["extraction"] = {"method": "ocr"}
    assert audit(raw, 3)["status"] == "missing_heading"


def test_statement_expansion_preserves_scope_and_adds_visible_heading_dependencies():
    raw = sources()
    parent = statement_context_pages("母公司财务报表的现金净增加额", raw, [])
    assert parent["added_page_ids"] == ["123456-2021:11"]
    consolidated = statement_context_pages("合并财务报表的现金净增加额", raw, ["123456-2021:11"])
    assert consolidated["added_page_ids"] == ["123456-2021:10"]
    assert statement_context_pages("现金净增加额", raw, [])["status"] == "scope_not_unique"
    assert statement_context_pages("比较母公司报表与合并报表", raw, [])["added_page_ids"] == []


def test_statement_expansion_caps_whole_dependency_groups_and_excludes_ocr():
    raw = sources()
    bounded = statement_context_pages("合并财务报表的现金净增加额", raw, [], max_additional=1)
    assert bounded["added_page_ids"] == ["123456-2021:10"]
    assert bounded["omitted_groups"][0]["target_page_id"] == "123456-2021:11"
    raw["123456-2021:11"]["extraction"] = {"method": "ocr"}
    assert statement_context_pages("母公司财务报表的现金净增加额", raw, [])["added_page_ids"] == []


def test_source_label_context_prioritizes_arbitrary_requested_row_and_keeps_its_title():
    raw = sources()
    raw["123456-2021:9"] = {
        "page_id": "123456-2021:9", "report_id": "123456-2021", "page": 9,
        "rows": [{"type": "text", "text": "合并资产负债表"},
                 {"type": "excel", "text": "其他应收款 | 999 | 888"}]}
    raw["123456-2021:11"]["rows"][0]["text"] = "六、支付的各项税费 | 10 | 8"
    result = statement_context_pages("合并财务报表支付的各项税费是多少？", raw, [],
                                     max_additional=2, policy="scope-and-label")
    assert result["added_page_ids"] == ["123456-2021:10", "123456-2021:11"]
    assert result["matched_source_labels"] == [{
        "page_id": "123456-2021:11", "row": 0, "label": "支付的各项税费", "statement": "现金流量"}]
    assert result["witnesses"][0]["required_page_ids"] == ["123456-2021:10", "123456-2021:11"]
    fallback = statement_context_pages("合并财务报表没有同名行的语义问题", raw, [], policy="scope-and-label")
    original = statement_context_pages("合并财务报表没有同名行的语义问题", raw, [])
    assert fallback["added_page_ids"] == original["added_page_ids"]


def test_scope_ranges_preserve_same_page_title_boundary_and_visible_dependencies():
    raw = sources()
    ranges = statement_scope_ranges(raw, list(raw))
    continuation = next(row for row in ranges if row["page_id"].endswith(":11") and row["row_start"] == 0)
    assert continuation["scope"] == "consolidated"
    assert continuation["row_end"] == 0
    parent = next(row for row in ranges if row["page_id"].endswith(":11") and row["row_start"] == 2)
    assert parent["scope"] == "parent" and parent["row_end"] == 3
    assert parent["heading"]["row"] == 1
    visible_only = statement_scope_ranges(raw, ["123456-2021:11"])
    assert visible_only == [parent]
    raw["123456-2021:11"]["extraction"] = {"method": "ocr"}
    assert statement_scope_ranges(raw, ["123456-2021:11"]) == []
