"""Conservative table continuity with exact row-level source references."""

import re
from collections import Counter
from copy import deepcopy

from ragrag.cleaning import normalize
from ragrag.financial_units import is_monetary_label

_UNIT = re.compile(r"(?:单位|币种)\s*[:：]")
_YEAR_CELL = re.compile(r"^(?:19|20)\d{2}(?:年(?:末|初|底|度)?|年\d{1,2}月\d{1,2}日)?$")
_HEADER_WORD = re.compile(
    r"项目|名称|类别|种类|类型|本期|上期|本年|上年|期末|期初|年末|年初|金额|数量|比例|占比|"
    r"单位|币种|余额|发生额|账面|减值|准备|收入|成本|税率|期限|年限|股数|持股|时间|日期|"
    r"进度|阶段|用途|内容|来源|专业|学历|人数|币别|交易|关联方|审计|姓名|职务|"
    r"性别|年龄|任期|任职|状态|增持|减持|增减|变动|意见|建议|职责|网站|索引|季度"
)
_PROSE = re.compile(r"关于|审议通过|有限公司|按照|本公司|不适用|[。；;《》]")
_HEADING = re.compile(r"^(?:第[一二三四五六七八九十百\d]+节|[一二三四五六七八九十百]+[、.．]|"
                      r"[（(]?[0-9一二三四五六七八九十]+[)）、.．])\s*.{1,70}$")
_CHECKBOX = re.compile(r"[□√☑✓].*(?:适用|不适用)")
_NUMERIC = re.compile(r"^[（(+-]?\d[\d,，]*(?:\.\d+)?(?:[%％]|[)）])?$")
_DATA_STATUS = {"项目验收", "项目验收完结", "已完成", "未完成", "进行中", "研发中", "已结题",
                "结题", "完成", "在研", "是", "否"}
_SUMMARY_CODE = re.compile(r"合计\s*\([A-Z]\d(?:[+＋][A-Z]\d)*\)")


def cells(text):
    return [normalize(cell) for cell in text.split("|")]


def is_header_row(text, *, contract_headers=False):
    """Reject numeric data and long prose even when it contains '项目' or '收入'."""
    values = cells(text)
    nonempty = [value for value in values if value]
    if len(values) < 2 or len(nonempty) < 2 or max(map(len, nonempty), default=0) > 40:
        return False
    for value in nonempty:
        if value in _DATA_STATUS or _SUMMARY_CODE.search(value):
            return False
        if _NUMERIC.fullmatch(value.replace(" ", "")) and not _YEAR_CELL.fullmatch(value):
            return False
        # A narrative cell containing an amount is not a column label.
        if re.search(r"\d[\d,]*\.\d+|\d{4}[-/]\d{1,2}[-/]\d{1,2}", value) or _PROSE.search(value):
            return False
    if (contract_headers and nonempty[0] == "合同分类"
            and all(re.fullmatch(r"分部(?:[一二三四五六七八九十\d]+)?|合计", value)
                    for value in nonempty[1:])):
        return True
    years = sum(bool(_YEAR_CELL.fullmatch(value)) for value in nonempty)
    words = sum(bool(_HEADER_WORD.search(value) or value in {"增", "减", "变动"}) and len(value) <= 24
                and not _YEAR_CELL.fullmatch(value) for value in nonempty)
    # Split director records contain years too. Sparse year fragments do not
    # replace a real table header, and a non-year data cell must not masquerade as one.
    if years and not words and (years != len(nonempty) or len(nonempty) / len(values) < .6):
        return False
    labels = years + words
    return labels >= 2 and labels / len(nonempty) >= 2 / 3


def source_ref(page, row_index, text):
    return {"page_id": page["page_id"], "row_index": row_index, "text": text,
            "raw_text": page["rows"][row_index]["text"]}


def visible_rows(page):
    result = []
    for index, row in enumerate(page["rows"]):
        text = normalize(row["text"])
        if not text or (row["type"] in {"页眉", "页脚"} and not is_monetary_label(text)):
            continue
        if row["type"] != "excel" and re.fullmatch(r"\d{1,4}(?:/\d{1,4})?", text):
            continue
        result.append((index, {**row, "text": text}))
    return result


def annotate_table_context(pages, max_page_hops=3, *, contract_headers=False):
    """Carry only a continuous, equal-width table across adjacent physical pages.

    Text between tables resets active metadata. A table header anchors inheritance;
    unknown headers and blank financial values remain unknown.
    """
    state = {}
    output = []
    counts = Counter()
    for page in sorted(pages, key=lambda item: (item["report_id"], item["page"])):
        previous = state.get(page["report_id"])
        active = None
        if previous and previous["page"] + 1 == page["page"] and previous["ends_with_table"]:
            candidate = previous["table"]
            if candidate and candidate["headers"] and page["page"] - candidate["origin_page"] <= max_page_hops:
                active = deepcopy(candidate)
        pending_units = []
        pending_unit_position = -100
        subject = None
        header_fragment = None
        annotated = []
        for row_index, row in visible_rows(page):
            text = row["text"]
            reference = source_ref(page, row_index, text)
            row_out = {**row, "source_row": row_index, "header_sources": [], "unit_sources": [],
                       "table_id": "", "checkbox_subject_source": None}
            if (_UNIT.search(text) and len(text) < 120) or is_monetary_label(text):
                # Unit lines describe the next local table, never arbitrary later tables.
                if active:
                    active = None
                if row_index - pending_unit_position <= 2:
                    pending_units.append(reference)
                else:
                    pending_units = [reference]
                pending_unit_position = row_index
                row_out["context_kind"] = "unit"
            elif row["type"] != "excel":
                if _CHECKBOX.search(text) and subject and row_index - subject["row_index"] <= 2:
                    row_out["checkbox_subject_source"] = subject
                    counts["bound_checkboxes"] += 1
                if text in {"续表", "(续)", "（续）"} and active:
                    row_out["context_kind"] = "continuation_marker"
                else:
                    active = None
                    if _HEADING.match(text) or row_index - pending_unit_position > 3:
                        pending_units = []
                if not _CHECKBOX.search(text) and len(text) <= 100 and (
                    _HEADING.match(text) or re.search(r"情况|计划|事项|适用性|政策$", text)
                ):
                    subject = reference
                else:
                    subject = None
            else:
                values = cells(text)
                header = is_header_row(text, contract_headers=contract_headers)
                nonempty = [value for value in values if value]
                fragment = (len(values) > 2 and len(nonempty) == 1
                            and not re.search(r"\d", nonempty[0]))
                unit_row = bool(active and active["headers"] and not active["seen_data"] and nonempty
                                and all(re.fullmatch(r"\(?[元万亿股人吨%年月日个平方米/]+\)?", value)
                                        for value in nonempty))
                if unit_row:
                    header = True
                if active and (active["width"] != len(values) or (
                    header and active["seen_data"] and text not in [r["text"] for r in active["headers"]]
                )):
                    active = None
                if active is None:
                    active = {
                        "id": f"{page['page_id']}:{row_index}", "width": len(values),
                        "headers": [], "units": pending_units if row_index - pending_unit_position <= 4 else [],
                        "origin_page": page["page"], "seen_data": False,
                    }
                    pending_units = []
                if header and not active["seen_data"] and len(active["headers"]) < 3:
                    if (header_fragment and len(active["headers"]) < 2
                            and header_fragment["width"] == len(values)
                            and row_index - header_fragment["reference"]["row_index"] <= 2):
                        active["headers"].append(header_fragment["reference"])
                    active["headers"].append(reference)
                elif not header and not fragment:
                    active["seen_data"] = True
                row_out.update(
                    table_id=active["id"], header_sources=list(active["headers"]),
                    unit_sources=list(active["units"]),
                    context_kind="header" if header else "table_fragment" if fragment else "table_data",
                )
                if any(ref["page_id"] != page["page_id"] for ref in active["headers"]):
                    counts["rows_with_cross_page_header"] += 1
                if any(ref["page_id"] != page["page_id"] for ref in active["units"]):
                    counts["rows_with_cross_page_unit"] += 1
                counts["header_rows" if header else "table_data_rows"] += 1
                header_fragment = ({"reference": reference, "width": len(values)}
                                   if fragment and _HEADER_WORD.search(nonempty[0]) else None)
            if row["type"] != "excel":
                header_fragment = None
            annotated.append(row_out)
        ends_with_table = bool(annotated and annotated[-1]["type"] == "excel"
                               and annotated[-1].get("table_id"))
        state[page["report_id"]] = {"page": page["page"], "table": active,
                                    "ends_with_table": ends_with_table}
        output.append({**page, "rows": annotated, "table_context_version": "strict-v4"})
    return output, dict(counts)


def inherited_sources(page):
    sources = {}
    local_texts = {}
    for row in page["rows"]:
        if row.get("table_id"):
            local_texts.setdefault(row["table_id"], set()).add(row["text"])
    for row in page["rows"]:
        if row.get("context_kind") != "table_data":
            continue
        for reference in row.get("header_sources", []) + row.get("unit_sources", []):
            if (reference["page_id"] != page["page_id"]
                    and reference["text"] not in local_texts.get(row.get("table_id"), set())):
                key = (reference["page_id"], reference["row_index"])
                entry = sources.setdefault(key, {**reference, "target_rows": []})
                entry["target_rows"].append(row["source_row"])
    return list(sources.values())
