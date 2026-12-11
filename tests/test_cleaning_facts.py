from ragrag.cleaning import build_chunks


def test_repeated_applicability_at_a_page_edge_is_evidence():
    pages = [
        {"page_id": f"601689-2020:{number}", "page": number, "report_id": "601689-2020",
         "company": "拓普集团", "company_full": "宁波拓普集团股份有限公司",
         "stock_code": "601689", "year": "2020",
         "rows": [{"type": "text", "text": ""},
                  {"type": "页眉", "text": "宁波拓普集团股份有限公司2020年年度报告"},
                  {"type": "text", "text": "□适用√不适用"},
                  {"type": "页脚", "text": f"{number}/188"}]}
        for number in range(128, 134)]
    config = {"clean": True, "chunk_chars": 800, "overlap": 120}
    old, _ = build_chunks(pages, config)
    assert old == []
    repaired, audit = build_chunks(pages, {**config, "conservative_edges": True})
    assert len(repaired) == 6
    assert all("□适用√不适用" in doc.content for doc in repaired)
    assert audit["retained_rows"]["repeated_body"] == 6
    assert audit["removed_rows"]["tagged_header_footer"] == 12
    focused, _ = build_chunks(pages, {**config, "edge_policy": "facts"})
    assert [doc.content for doc in focused] == [doc.content for doc in repaired]


def test_repeated_prose_and_unit_headers_survive_conservative_cleaning():
    pages = [
        {"page_id": f"123456-2021:{number}", "page": number, "report_id": "123456-2021",
         "company": "示例", "company_full": "示例股份有限公司", "stock_code": "123456", "year": "2021",
         "rows": [{"type": "text", "text": "示例股份有限公司2021年年度报告"},
                  {"type": "页眉", "text": "人民币千元"},
                  {"type": "text", "text": "本公司不承担担保责任。"}]}
        for number in range(1, 7)]
    docs, audit = build_chunks(pages, {"clean": True, "chunk_chars": 800, "overlap": 120,
                                     "conservative_edges": True})
    assert all("人民币千元" in doc.content and "不承担担保责任" in doc.content for doc in docs)
    assert all("示例股份有限公司2021年年度报告" not in doc.content for doc in docs)
    assert audit["retained_rows"]["tagged_fact"] == 6
