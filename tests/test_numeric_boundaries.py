from ragrag.cleaning import build_chunks, numeric_safe_span


def test_partial_negative_amount_is_extended_to_its_original_source_token():
    text = "金额 -12,345.67 元；比例 12.25% ，另有(123.45)。"
    start, end = numeric_safe_span(text, text.index("345"), text.index(".67") + 2)
    assert text[start:end] == "-12,345.67"
    start, end = numeric_safe_span(text, text.index("25%"), text.index("25%") + 2)
    assert text[start:end] == "12.25%"
    start, end = numeric_safe_span(text, text.index("123") + 1, text.index("123") + 3)
    assert text[start:end] == "(123.45)"


def test_overlap_repair_preserves_source_offsets_and_default_documents():
    text = ("营业收入为 -123,456,789.12 元。营业成本为 98,765,432.10 元。\n" * 20).strip()
    page = {"page_id": "123456-2021:1", "report_id": "123456-2021", "page": 1,
            "company": "示例", "company_full": "示例股份有限公司", "stock_code": "123456", "year": "2021",
            "rows": [{"type": "text", "text": text}]}
    config = {"clean": True, "chunk_chars": 100, "overlap": 17}
    original, before = build_chunks([page], config)
    fixed, after = build_chunks([page], {**config, "preserve_numeric_tokens": True})
    assert before["numeric_boundaries"]["chunks_with_partial_number"] > 0
    assert after["numeric_boundaries"]["repaired_chunks"] == before["numeric_boundaries"]["chunks_with_partial_number"]
    assert len(original) == len(fixed)
    for doc in fixed:
        body = doc.content.split("\n", 1)[1]
        start = doc.meta["split_idx_start"]
        assert text[start:start + len(body)] == body
        assert numeric_safe_span(text, start, start + len(body)) == (start, start + len(body))
    assert [doc.to_dict() for doc in original] == [doc.to_dict() for doc in build_chunks([page], config)[0]]
