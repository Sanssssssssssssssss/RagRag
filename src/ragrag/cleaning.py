"""Conservative annual-report cleaning with original page provenance."""

import re
import unicodedata
from collections import Counter, defaultdict

from haystack import Document
from haystack.components.preprocessors import RecursiveDocumentSplitter

from ragrag.artifacts import fingerprint

_NUMBER_TOKEN = re.compile(r"\(?[+\-−]?\d(?:[\d,]*\d)?(?:\.\d+)?[%％]?\)?")
_FACT_EDGE = re.compile(r"[□√☑✓].*(?:适用|不适用)|(?:单位|币种)\s*[:：]|"
                        r"^(?:人民币|美元|港币|港元|日元|欧元)(?:亿元|百万元|万元|千元|元)$")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).replace("\u200b", "").replace("\x00", "")
    return re.sub(r"[ \t]+", " ", text).strip()


def numeric_safe_span(text, start, end, *, number_spans=None):
    """Extend a source slice to whole numeric tokens; never alter a number."""
    if not 0 <= start <= end <= len(text):
        raise ValueError("Invalid source text span")
    spans = number_spans if number_spans is not None else [
        match.span() for match in _NUMBER_TOKEN.finditer(text)]
    for left, right in spans:
        if right - left > 64:
            continue
        if left < start < right:
            start = left
        if left < end < right:
            end = right
    return start, end


def report_edge_counts(pages):
    edge_counts = defaultdict(Counter)
    for page in pages:
        edges = page["rows"][:2] + page["rows"][-2:]
        for line in {normalize(row["text"]) for row in edges if row["type"] != "excel"}:
            if 0 < len(line) < 80:
                edge_counts[page["report_id"]][line] += 1
    return edge_counts


def is_report_boilerplate(text, page):
    compact = re.sub(r"\s+", "", text)
    company_names = {re.sub(r"\s+", "", normalize(page.get(key, "")))
                     for key in ("company", "company_full")}
    if compact in company_names - {""}:
        return True
    return bool("年度报告" in compact and len(compact) <= 75 and (
        re.fullmatch(r"(?:19|20)\d{2}年?年度报告(?:全文|摘要)?", compact)
        or any(name and compact.startswith(name) for name in company_names)))


def clean_page_rows(page, config, edges, page_count):
    """Keep original row indexes and count every removal and protected fact."""
    policy = config.get("edge_policy", "conservative" if config.get("conservative_edges") else "legacy")
    if policy not in {"legacy", "facts", "conservative"}:
        raise ValueError("Unknown edge cleaning policy")
    kept, removed, retained = [], Counter(), Counter()
    for index, row in enumerate(page["rows"]):
        text = normalize(row["text"]) if config["clean"] else row["text"]
        if config["clean"]:
            protect = policy != "legacy"
            if row["type"] in {"页眉", "页脚"}:
                if protect and _FACT_EDGE.search(text):
                    retained["tagged_fact"] += 1
                else:
                    removed["tagged_header_footer"] += 1
                    continue
            is_edge = index < 2 or index >= len(page["rows"]) - 2
            repeated = edges[text] >= max(5, page_count // 4)
            if row["type"] != "excel" and is_edge:
                if re.fullmatch(r"\d{1,4}", text):
                    removed["repeated_edge_or_page_number"] += 1
                    continue
                if repeated:
                    if protect and (_FACT_EDGE.search(text) or
                                    (policy == "conservative" and not is_report_boilerplate(text, page))):
                        retained["repeated_body"] += 1
                    else:
                        removed["repeated_edge_or_page_number"] += 1
                        continue
            if not text:
                removed["empty"] += 1
                continue
            if kept and text == kept[-1][1] and row["type"] != "excel":
                removed["adjacent_duplicate_text"] += 1
                continue
        kept.append((index, text))
    return kept, removed, retained


def build_chunks(pages: list[dict], config: dict) -> tuple[list[Document], dict]:
    edge_counts = report_edge_counts(pages)
    page_counts = Counter(page["report_id"] for page in pages)
    removed = Counter()
    retained = Counter()
    splitter = RecursiveDocumentSplitter(
        split_length=config["chunk_chars"], split_overlap=config["overlap"],
        split_unit="char", separators=["\n\n", "\n", "。", "；", " "],
    )
    chunks = []
    boundary_audit = Counter()
    input_characters = output_characters = 0
    for page in pages:
        input_characters += sum(len(row["text"]) for row in page["rows"])
        kept, page_removed, page_retained = clean_page_rows(
            page, config, edge_counts[page["report_id"]], page_counts[page["report_id"]])
        removed.update(page_removed)
        retained.update(page_retained)
        lines = [text for _, text in kept]
        text = "\n".join(lines).strip()
        output_characters += len(text)
        if not text:
            continue
        metadata = {key: page[key] for key in
                    ("report_id", "page_id", "page", "company", "company_full", "stock_code", "year")}
        metadata["page_number"] = page["page"]
        source = Document(id=page["page_id"], content=text, meta=metadata)
        split_docs = splitter.run(documents=[source])["documents"]
        number_spans = [match.span() for match in _NUMBER_TOKEN.finditer(text)]
        for position, doc in enumerate(split_docs):
            body, meta = doc.content, dict(doc.meta)
            start = meta["split_idx_start"]
            end = start + len(body)
            if text[start:end] != body:
                boundary_audit["unaligned_splitter_spans"] += 1
                if config.get("preserve_numeric_tokens"):
                    raise ValueError("Splitter text does not match its claimed source span")
            else:
                safe_start, safe_end = numeric_safe_span(text, start, end, number_spans=number_spans)
                if (start, end) != (safe_start, safe_end):
                    boundary_audit["chunks_with_partial_number"] += 1
                    if config.get("preserve_numeric_tokens"):
                        body = text[safe_start:safe_end]
                        meta.pop("_split_overlap", None)
                        meta.update(original_split_idx_start=start, split_idx_start=safe_start,
                                    numeric_boundary_repaired=True, source_text_span=[safe_start, safe_end])
                        boundary_audit["repaired_chunks"] += 1
            # The retrieval text includes a report header; the source body stays readable.
            content = f"{page['company']} {page['year']}年年度报告 第{page['page']}页\n{body}"
            chunks.append(Document(
                id=fingerprint([page["page_id"], config["clean"], config["chunk_chars"],
                                config["overlap"], position, content]),
                content=content,
                meta={**meta, "page_number": page["page"], "chunk_position": position},
            ))
    return chunks, {
        "pages": len(pages), "chunks": len(chunks),
        "input_characters": input_characters, "output_characters": output_characters,
        "removed_rows": dict(removed),
        "retained_rows": dict(retained),
        "numeric_boundaries": dict(boundary_audit),
        "empty_pages_after_processing": len(pages) - len({doc.meta["page_id"] for doc in chunks}),
    }
