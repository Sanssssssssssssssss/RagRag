"""Document-only section inheritance and table-aware evidence chunks."""

import re
from collections import Counter, defaultdict

from haystack import Document

from ragrag.artifacts import fingerprint
from ragrag.cleaning import normalize
from ragrag.ocr import positioned_row

_MAJOR = re.compile(r"^第[一二三四五六七八九十百\d]+节\s*.+$")
_NUMBERED = re.compile(r"^(?:[一二三四五六七八九十百]+[、.．]|[（(]?[0-9一二三四五六七八九十]+[)）、.．])\s*.{2,55}$")
_SCOPE_HEADING = re.compile(r"^(?:第?[一二三四五六七八九十百\d]+[、.．节]?\s*)?(合并|母公司).{0,12}(?:表|注释)$")
_UNIT = re.compile(r"(?:单位|币种)\s*[:：]")


def annotate_pages(pages):
    """Attach inherited headings to rows without changing their source text."""
    state = {}
    result = []
    for page in sorted(pages, key=lambda p: (p["report_id"], p["page"])):
        current = state.setdefault(page["report_id"], {"major": "", "heading": "", "scope": "unspecified",
                                                       "unit": "", "table_header": ""})
        rows, sections, scopes = [], [], []
        for source_row, row in enumerate(page["rows"]):
            text = normalize(row["text"])
            if row["type"] in {"页眉", "页脚"} or not text or re.fullmatch(r"\d{1,4}(?:/\d{1,4})?", text):
                continue
            if row["type"] != "excel":
                is_major = bool(_MAJOR.fullmatch(text))
                is_heading = bool(_NUMBERED.fullmatch(text) or _SCOPE_HEADING.fullmatch(text))
                if (page.get("extraction", {}).get("method") in {"ocr", "pdf_native"}
                        and re.match(r"^[（(]?\d+[.．]\d", text)):
                    # PDF line wraps can begin with a decimal from a narrative sentence.
                    is_heading = False
                if is_major:
                    current.update(major=text, heading="", scope="unspecified", unit="", table_header="")
                elif is_heading:
                    current["heading"] = text
                    current["table_header"] = ""
                if (is_major or is_heading) and "母公司" in text and ("报表" in text or "表" in text):
                    current["scope"] = "parent"
                elif (is_major or is_heading) and "合并" in text and ("报表" in text or "表" in text):
                    current["scope"] = "consolidated"
                elif is_heading and re.match(r"^[一二三四五六七八九十百]+[、.．]", text):
                    if "母公司财务报表" not in text:
                        current["scope"] = "unspecified"
                if _UNIT.search(text) and len(text) < 100:
                    current["unit"] = text
            elif is_table_header(text):
                current["table_header"] = text
            section = " > ".join(value for value in (current["major"], current["heading"]) if value)
            scopes.append(current["scope"])
            sections.append(section)
            rows.append({**row, "text": text, "source_row": source_row, "section_path": section,
                         "reporting_scope": current["scope"], "unit": current["unit"],
                         "table_header": current["table_header"]})
        scope_set = set(scopes) - {"unspecified"}
        result.append({
            **page, "rows": rows, "section_path": next((s for s in sections if s), ""),
            "reporting_scope": next(iter(scope_set)) if len(scope_set) == 1 else "mixed" if scope_set else "unspecified",
        })
    return result


def is_table_header(text):
    return "|" in text and bool(re.search(
        r"项目|本期|上期|本年|上年|期末|期初|营业收入|营业成本|比例|数量|单位|合同分类|销售模式|名称|金额", text,
    )) and len(re.findall(r"\d", text)) < 12


def page_document(page):
    scopes = {"parent": "母公司报表口径", "consolidated": "合并报表口径",
              "mixed": "本页存在多个报表口径", "unspecified": "未识别报表口径"}
    prefix = f"{page['company']} {page['year']}年年度报告 第{page['page']}页"
    parts = [prefix]
    if page.get("extraction", {}).get("method") == "ocr":
        parts.append("[来源：扫描件 OCR；页码为实际 PDF 页码。识别结果未经逐字人工核验，"
                     "数值粘连或列关系不明时不能猜测。]")
    elif page.get("extraction", {}).get("method") == "pdf_native":
        parts.append("[来源：原始 PDF 文字层；页码为实际 PDF 页码。"
                     "文字与位置直接提取，表格列归属仍需核对。]")
    positioned = page.get("extraction", {}).get("layout") == "coordinates"
    if positioned:
        coordinate_unit = "PDF 点" if page["extraction"]["method"] == "pdf_native" else "渲染图像像素"
        parts.append(f"[布局：x=左右位置，y=上下位置，单位为{coordinate_unit}，均相对于同一页。"
                     "按表头与数值的位置对应列；空位表示没有识别出内容，不表示0。"
                     "坐标是提取框位置，不是财务数值。]")
        if page.get("extraction", {}).get("orientation", {}).get("frames"):
            parts.append("[frame 标记独立的阅读坐标系；rot90/180/270 表示按原生文字方向转正。"
                         "只能在同一 frame 内对齐行列，不能把不同 frame 的坐标混合。]")
    previous = None
    for row in page["rows"]:
        context = (row.get("section_path", ""), row.get("reporting_scope", "unspecified"))
        if context != previous:
            parts.append(f"[章节线索：{context[0]}；{scopes[context[1]]}]")
            previous = context
        if positioned:
            parts.append(positioned_row(row))
        else:
            parts.append(row["text"])
    return Document(id=page["page_id"], content="\n".join(parts), meta={"context_enriched": True, **{
        key: page[key] for key in ("page_id", "report_id", "page", "company", "company_full",
                                  "stock_code", "year", "section_path", "reporting_scope")
    }, **({"extraction": page["extraction"]} if "extraction" in page else {})})


def structured_chunks(pages, chunk_chars=800, overlap=120, *, context_policy="legacy"):
    if context_policy not in {"legacy", "strict"}:
        raise ValueError("Unknown table context policy")
    enriched = annotate_pages(pages)
    if context_policy == "strict":
        from ragrag.table_context import annotate_table_context

        strict = {page["page_id"]: {row["source_row"]: row for row in page["rows"]}
                  for page in annotate_table_context(pages)[0]}
        for page in enriched:
            for row in page["rows"]:
                source = strict[page["page_id"]].get(row["source_row"], {})
                row["unit"] = "\n".join(ref["text"] for ref in source.get("unit_sources", []))
                row["table_header"] = "\n".join(ref["text"] for ref in source.get("header_sources", []))
                row["table_id"] = source.get("table_id", "")
    chunks, stats = [], Counter()
    for page in enriched:
        groups = []
        group = []
        last_type = None
        for row in page["rows"]:
            signature = (row["type"] == "excel", row["section_path"], row["reporting_scope"])
            if context_policy == "strict":
                signature += (row.get("table_id", ""),)
            if group and signature != last_type:
                groups.append(group)
                group = []
            group.append(row)
            last_type = signature
        if group:
            groups.append(group)
        for group_number, group in enumerate(groups):
            first = group[0]
            prefix = f"{page['company']} {page['year']}年年度报告 第{page['page']}页\n"
            scope = {"parent": "母公司口径", "consolidated": "合并口径"}.get(first["reporting_scope"], "")
            prefix += " ".join(x for x in (first["section_path"], scope, first["unit"]) if x) + "\n"
            header = first["table_header"] if first["type"] == "excel" else ""
            if context_policy == "strict" and first["type"] == "excel":
                header = max((row["table_header"] for row in group), key=len, default="")
            windows, buffer = [], []
            for row in group:
                text = row["text"]
                # Keep ordinary rows whole; oversized rows get bounded character windows.
                pieces = ([text] if len(text) <= chunk_chars else
                          [text[i:i + chunk_chars] for i in range(0, len(text), max(1, chunk_chars - overlap))])
                for piece in pieces:
                    if buffer and sum(len(x) + 1 for x in buffer) + len(piece) > chunk_chars:
                        windows.append(buffer)
                        buffer = []
                    buffer.append(piece)
            if buffer:
                windows.append(buffer)
            for position, lines in enumerate(windows):
                body = "\n".join(([header] if header and header not in lines else []) + lines)
                content = prefix + body
                chunks.append(Document(
                    id=fingerprint(["structured-v1" if context_policy == "legacy" else "structured-strict-v1",
                                    page["page_id"], group_number, position, content]),
                    content=content,
                    meta={**page_document_metadata(page), "section_path": first["section_path"],
                          "reporting_scope": first["reporting_scope"], "table": first["type"] == "excel",
                          "chunk_position": len(chunks)},
                ))
                stats["table_chunks" if first["type"] == "excel" else "text_chunks"] += 1
    return chunks, enriched, {"pages": len(pages), "chunks": len(chunks), **stats}


def page_document_metadata(page):
    return {key: page[key] for key in ("page_id", "report_id", "page", "company", "company_full", "stock_code", "year")}


def parent_page_map(documents):
    """Build page texts from annotated pages, excluding empty extracted pages."""
    return {page["page_id"]: page_document(page) for page in documents if page["rows"]}


def page_rank_fusion(branches, parents, *, weights=None, k=30, top_k=60):
    scores, snippets = defaultdict(float), defaultdict(list)
    weights = weights or [1.0] * len(branches)
    for docs, weight in zip(branches, weights, strict=True):
        seen = set()
        for doc in docs:
            page_id = doc.meta["page_id"]
            if page_id not in seen:
                seen.add(page_id)
                scores[page_id] += weight / (k + len(seen))
            if doc.id != page_id and doc.content not in snippets[page_id] and len(snippets[page_id]) < 2:
                snippets[page_id].append(doc.content)
            for snippet in doc.meta.get("retrieval_snippets", []):
                if snippet not in snippets[page_id] and len(snippets[page_id]) < 2:
                    snippets[page_id].append(snippet)
    result = []
    for page_id in sorted(scores, key=lambda key: (-scores[key], key))[:top_k]:
        parent = parents[page_id]
        result.append(Document(id=page_id, content=parent.content, score=scores[page_id],
                               meta={**parent.meta, "retrieval_snippets": snippets[page_id]}))
    return result
