"""Conservative witnesses for explicitly requested financial-statement scope."""

import re

from ragrag.cleaning import normalize
from ragrag.table_context import cells

_TITLE = re.compile(
    r"^(?:[（(]?[一二三四五六七八九十\d]+[)）、.．]?\s*)?"
    r"(合并|母公司)(资产负债|利润|现金流量|所有者权益变动|股东权益变动)表(?:[（(]续[)）])?$")
_RESET = re.compile(r"^第[一二三四五六七八九十百\d]+节|"
                    r"^(?:[一二三四五六七八九十\d]+[、.．]\s*)?.{0,12}(?:财务报表附注|报表注释)$")
_REQUEST = {
    "parent": re.compile(r"母公司(?:财务)?(?:报表|资产负债表|利润表|现金流量表|口径)"),
    "consolidated": re.compile(r"合并(?:财务)?(?:报表|资产负债表|利润表|现金流量表|口径)"),
}


def requested_statement_scope(question):
    scopes = [scope for scope, pattern in _REQUEST.items() if pattern.search(normalize(question))]
    return scopes[0] if len(scopes) == 1 else "ambiguous" if scopes else None


def statement_witness(reference, raw_pages, *, max_previous_pages=3):
    """Find an exact statement heading before a cell, retaining every intervening page."""
    pid, index = reference["page_id"], reference["row"]
    page = raw_pages[pid]
    if (type(index) is not int or not 0 <= index < len(page["rows"])
            or page["rows"][index]["type"] != "excel"
            or page.get("extraction", {}).get("method") in {"ocr", "pdf_native"}):
        return None
    witness = None
    for number in range(max(1, page["page"] - max_previous_pages), page["page"] + 1):
        source = raw_pages.get(f"{page['report_id']}:{number}")
        if source is None or source.get("extraction", {}).get("method") in {"ocr", "pdf_native"}:
            witness = None
            continue
        limit = index if source["page_id"] == pid else len(source["rows"])
        for row_index, row in enumerate(source["rows"][:limit]):
            if row["type"] in {"excel", "页眉", "页脚"}:
                continue
            text = normalize(row["text"])
            match = _TITLE.fullmatch(text)
            if match:
                witness = {
                    "scope": "consolidated" if match.group(1) == "合并" else "parent",
                    "statement": match.group(2), "page_id": source["page_id"],
                    "row": row_index, "raw_text": row["text"], "page": number,
                }
            elif _RESET.search(text):
                witness = None
    if witness:
        witness["required_page_ids"] = [
            f"{page['report_id']}:{number}" for number in range(witness["page"], page["page"] + 1)]
    return witness


def audit_statement_scope(question, references, raw_pages, allowed_pages):
    """Audit scope without silently changing selected cells, values, or evidence."""
    scope = requested_statement_scope(question)
    receipt = {"requested_scope": scope, "operands": []}
    if scope is None:
        return {**receipt, "status": "not_requested"}
    if scope == "ambiguous":
        return {**receipt, "status": "ambiguous_request"}
    if not references:
        return {**receipt, "status": "no_operands"}
    allowed = set(allowed_pages)
    for ref in references:
        witness = statement_witness(ref, raw_pages)
        status = ("missing_heading" if witness is None else
                  "scope_mismatch" if witness["scope"] != scope else
                  "missing_visible_pages" if not set(witness["required_page_ids"]) <= allowed else "verified")
        receipt["operands"].append({"cell": ref, "status": status, "witness": witness})
    statuses = {row["status"] for row in receipt["operands"]}
    receipt["status"] = next((status for status in (
        "scope_mismatch", "missing_heading", "missing_visible_pages") if status in statuses), "verified")
    return receipt


def statement_scope_ranges(raw_pages, visible_page_ids):
    """Describe heading applicability without changing original row numbers."""
    visible, ranges = set(visible_page_ids), []
    for pid in visible_page_ids:
        for index, row in enumerate(raw_pages[pid]["rows"]):
            if row["type"] != "excel":
                continue
            witness = statement_witness({"page_id": pid, "row": index}, raw_pages)
            if not witness or not set(witness["required_page_ids"]) <= visible:
                continue
            heading = {key: witness[key] for key in ("page_id", "row", "raw_text")}
            previous = ranges[-1] if ranges else None
            if (previous and previous["page_id"] == pid and previous["row_end"] == index - 1
                    and previous["heading"] == heading):
                previous["row_end"] = index
            else:
                ranges.append({"page_id": pid, "row_start": index, "row_end": index,
                               "scope": witness["scope"], "statement": witness["statement"],
                               "heading": heading})
    return ranges


def statement_context_pages(question, raw_pages, present_page_ids, *, max_additional=16, policy="scope-all"):
    """Add bounded original statement pages using only the requested report scope."""
    if policy not in {"scope-all", "scope-and-label"} or type(max_additional) is not int or max_additional < 1:
        raise ValueError("Choose a supported statement context policy and positive page limit")
    scope = requested_statement_scope(question)
    receipt = {"requested_scope": scope, "max_additional_pages": max_additional,
               "policy": policy, "added_page_ids": [], "witnesses": [], "omitted_groups": [],
               "matched_source_labels": []}
    if scope not in {"parent", "consolidated"}:
        return {**receipt, "status": "scope_not_unique"}
    candidates = []
    for page in sorted(raw_pages.values(), key=lambda item: item["page"]):
        for index, row in enumerate(page["rows"]):
            if row["type"] != "excel":
                continue
            witness = statement_witness({"page_id": page["page_id"], "row": index}, raw_pages)
            if not witness or witness["scope"] != scope:
                continue
            label = re.sub(r"^[一二三四五六七八九十\d]+[、.．]\s*", "", normalize(cells(row["text"])[0]))
            label = label.split("(")[0].strip()
            matched = len(label) >= 3 and label in normalize(question)
            candidates.append((page["page_id"], index, witness, label, matched))
    if policy == "scope-and-label":
        matched = [item for item in candidates if item[4]]
        receipt["matched_source_labels"] = [
            {"page_id": pid, "row": index, "label": label, "statement": witness["statement"]}
            for pid, index, witness, label, _ in matched]
        if matched:
            statements = {item[2]["statement"] for item in matched}
            # First include matched cells with their entire title-to-cell path.
            # Remaining space can retain other pages from those statement types.
            candidates = matched + [item for item in candidates if not item[4] and item[2]["statement"] in statements]
    present = set(present_page_ids)
    for pid, _, witness, _, _ in candidates:
        needed = [source for source in witness["required_page_ids"] if source not in present]
        if not needed:
            continue
        if len(receipt["added_page_ids"]) + len(needed) > max_additional:
            group = {"target_page_id": pid, "required_page_ids": needed}
            if group not in receipt["omitted_groups"]:
                receipt["omitted_groups"].append(group)
            continue
        receipt["added_page_ids"].extend(needed)
        receipt["witnesses"].append(witness)
        present.update(needed)
    return {**receipt, "status": "expanded" if receipt["added_page_ids"] else "unchanged"}
