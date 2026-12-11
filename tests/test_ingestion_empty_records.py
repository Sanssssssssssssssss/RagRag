import json

from ragrag.prepare import parse_report


def test_empty_source_placeholders_do_not_discard_valid_report_rows():
    rows = [{}, {"page": 1, "type": "text", "inside": "营业收入：-1.25万元"}, {},
            {"page": 2, "type": "excel", "inside": "['收入', '-12500', '元']"}]
    raw = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows).encode("utf-8-sig")
    pages, audit = parse_report(raw, {"report_id": "123456-2021"})
    assert [page["page_id"] for page in pages] == ["123456-2021:1", "123456-2021:2"]
    assert pages[0]["rows"][0]["text"] == "营业收入：-1.25万元"
    assert pages[1]["rows"][0]["text"] == "收入 | -12500 | 元"
    assert audit["empty_record_lines"] == [1, 3]
    assert audit["parse_error_lines"] == []


def test_empty_placeholder_handling_still_rejects_malformed_nonempty_records():
    rows = [{"inside": "missing page"}, {"page": True}, {"page": 0}, {"page": -1}, [], "broken"]
    raw = "\n".join(json.dumps(row) for row in rows).encode()
    pages, audit = parse_report(raw, {"report_id": "123456-2021"})
    assert pages == []
    assert audit["empty_record_lines"] == []
    assert audit["parse_error_lines"] == [1, 2, 3, 4, 5, 6]
