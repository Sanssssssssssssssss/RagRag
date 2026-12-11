"""Content availability checks distinct from successful source parsing."""

import re

from ragrag.cleaning import normalize

_CID = re.compile(r"\(cid:\d+\)")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")


def report_quality(pages):
    empty, header_only, replacement_pages = [], [], []
    unmapped_pages, unmapped_count, has_readable_han = [], 0, False
    physical = {page["page"] for page in pages}
    for page in pages:
        visible = [(row["type"], normalize(row["text"])) for row in page["rows"]
                   if normalize(row["text"])]
        if not visible:
            empty.append(page["page_id"])
        elif not any(kind not in {"页眉", "页脚"} and not re.fullmatch(r"\d{1,4}(?:/\d{1,4})?", text)
                     for kind, text in visible):
            header_only.append(page["page_id"])
        if any("\ufffd" in text for _, text in visible):
            replacement_pages.append(page["page_id"])
        page_cids = 0
        for kind, text in visible:
            if kind in {"页眉", "页脚"}:
                continue
            if "(cid:" in text:
                page_cids += len(_CID.findall(text))
            if not has_readable_han and _HAN.search(text):
                has_readable_han = True
        if page_cids:
            unmapped_pages.append(page["page_id"])
            unmapped_count += page_cids
    maximum = max(physical, default=0)
    missing = sorted(set(range(1, maximum + 1)) - physical)
    substantive = len(pages) - len(empty) - len(header_only)
    return {
        "recorded_pages": len(pages), "maximum_recorded_page": maximum,
        "empty_source_pages": empty, "header_footer_only_pages": header_only,
        "missing_physical_pages_before_last": missing, "replacement_character_pages": replacement_pages,
        "substantive_pages": substantive, "all_content_missing": substantive == 0,
        "unmapped_character_ids": unmapped_count, "unmapped_character_pages": unmapped_pages,
        "unreadable_character_mapping": unmapped_count >= 100 and not has_readable_han,
        "boundary": "Text availability only. Empty or absent pages require original-PDF review; "
                    "their existence alone does not prove extraction corruption. CID placeholders "
                    "flag unresolved font mapping; scattered placeholders do not invalidate a whole report.",
    }
