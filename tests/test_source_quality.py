from ragrag.source_quality import report_quality


def test_empty_source_and_gaps_are_different_from_header_only_pages():
    pages = [
        {"page": 1, "page_id": "r:1", "rows": [{"type": "text", "text": ""}]},
        {"page": 2, "page_id": "r:2", "rows": [{"type": "页眉", "text": "年报"},
                                           {"type": "text", "text": "2/4"}]},
        {"page": 4, "page_id": "r:4", "rows": [{"type": "excel", "text": "收入 | 0 | -10"}]},
    ]
    result = report_quality(pages)
    assert result["empty_source_pages"] == ["r:1"]
    assert result["header_footer_only_pages"] == ["r:2"]
    assert result["missing_physical_pages_before_last"] == [3]
    assert result["substantive_pages"] == 1
    assert not result["all_content_missing"]
    assert report_quality(pages[:2])["all_content_missing"]


def test_nonempty_character_ids_do_not_count_as_readable_chinese():
    page = {"page": 1, "page_id": "r:1", "rows": [
        {"type": "页眉", "text": "公司年报"},
        {"type": "excel", "text": "(cid:14933)" * 100 + " | 182,161,204.69"},
    ]}
    quality = report_quality([page])
    assert not quality["all_content_missing"]
    assert quality["unreadable_character_mapping"]
    assert quality["unmapped_character_ids"] == 100
    page["rows"].append({"type": "text", "text": "仍有可读中文正文"})
    assert not report_quality([page])["unreadable_character_mapping"]
    page["rows"] = [{"type": "text", "text": "A literal example (cid:123)"}]
    assert not report_quality([page])["unreadable_character_mapping"]
