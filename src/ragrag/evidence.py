"""Assemble exact source excerpts without assigning a foreign row to a local citation."""

from collections import defaultdict
from dataclasses import replace

from haystack import Document

from ragrag.artifacts import fingerprint
from ragrag.table_context import inherited_sources


def assemble_evidence(documents, raw_pages, annotated_pages, *, top_k=8, max_source_pages=12,
                      include_intermediate=False):
    """Keep primary pages fixed and add only verified table header/unit excerpts.

    A source that is already a primary page keeps its own citation. If its needed
    row was beyond the generation character cap, prepend an exact excerpt there.
    The caller must pass all returned documents to the generator.
    """
    primary = {}
    for document in documents:
        primary.setdefault(document.meta["page_id"], document)
        if len(primary) >= top_k:
            break
    sources = defaultdict(dict)
    applies_to = defaultdict(set)
    target_rows = defaultdict(lambda: defaultdict(set))
    for page_id in primary:
        annotated = annotated_pages.get(page_id)
        if annotated is None:
            continue
        for reference in inherited_sources(annotated):
            source_id = reference["page_id"]
            raw = raw_pages.get(source_id)
            if raw is None or raw["report_id"] != raw_pages[page_id]["report_id"]:
                raise ValueError("Missing or cross-report table source")
            index = reference["row_index"]
            if index < 0 or index >= len(raw["rows"]) or raw["rows"][index]["text"] != reference["raw_text"]:
                raise ValueError("Table source row changed")
            sources[source_id][index] = reference
            applies_to[source_id].add(page_id)
            target_rows[source_id][page_id].update(reference["target_rows"])

    output = list(primary.values())
    positions = {page_id: i for i, page_id in enumerate(primary)}
    included, omitted, auxiliary_ids = [], [], []
    for source_id, rows in sources.items():
        references = [rows[index] for index in sorted(rows)]
        if source_id in primary:
            visible = primary[source_id].content[:10000]
            missing = [ref for ref in references if ref["text"] not in visible and ref["raw_text"] not in visible]
            if missing:
                prefix = "本页续表来源行摘录（保留原文）：\n" + "\n".join(ref["raw_text"] for ref in missing) + "\n"
                doc = output[positions[source_id]]
                output[positions[source_id]] = replace(
                    doc, content=prefix + doc.content, meta={**doc.meta, "context_enriched": True},
                )
        elif len(auxiliary_ids) < max_source_pages:
            bindings = []
            for target_id in sorted(target_rows[source_id]):
                indices = sorted(target_rows[source_id][target_id])
                bindings.append(f"{target_id} 原始行 {','.join(map(str, indices))}")
            content = ("续表表头及单位来源摘录。只适用于下面定位的续表行，不适用于目标页的其他表格。\n"
                       + "\n".join(bindings) + "\n"
                       + "\n".join(f"原始行 {ref['row_index']}：{ref['raw_text']}" for ref in references))
            if len(content) > 10000:
                omitted.append({"page_id": source_id, "reason": "source_excerpt_over_character_cap"})
                continue
            output.append(Document(
                id=f"table-source:{source_id}", content=content,
                meta={"page_id": source_id, "report_id": raw_pages[source_id]["report_id"],
                      "context_enriched": True, "auxiliary_table_source": True},
            ))
            auxiliary_ids.append(source_id)
        else:
            omitted.append({"page_id": source_id, "reason": "source_page_cap"})
            continue
        included.extend({**ref, "applies_to": sorted(applies_to[source_id]),
                         "target_rows_by_page": {pid: sorted(indices)
                                                 for pid, indices in target_rows[source_id].items()}}
                        for ref in references)
        for target_id, indices in target_rows[source_id].items():
            first = min(indices)
            anchor = next(row["text"] for row in annotated_pages[target_id]["rows"]
                          if row["source_row"] == first)
            position = positions[target_id]
            doc = output[position]
            if doc.content.count(anchor) == 1:
                marker = (f"[以下续表原始行 {','.join(map(str, sorted(indices)))} 的列标题或单位"
                          f"参见来源页 {source_id}；本页其他表格不适用]\n")
                output[position] = replace(doc, content=doc.content.replace(anchor, marker + anchor, 1),
                                           meta={**doc.meta, "context_enriched": True})
    bridges = []
    if include_intermediate:
        needed = {}
        for page_id in primary:
            page = raw_pages[page_id]
            for row in annotated_pages.get(page_id, {}).get("rows", []):
                if row.get("context_kind") != "table_data":
                    continue
                references = row.get("header_sources", []) + row.get("unit_sources", [])
                first = min([page["page"]] + [raw_pages[ref["page_id"]]["page"] for ref in references])
                for number in range(first + 1, page["page"]):
                    bridge = f"{page['report_id']}:{number}"
                    if bridge not in raw_pages or not any(
                        other.get("table_id") == row["table_id"]
                        for other in annotated_pages.get(bridge, {}).get("rows", [])
                    ):
                        raise ValueError("Intermediate page does not preserve the annotated table continuation")
                    needed.setdefault(bridge, set()).add(page_id)
        present = {doc.meta["page_id"] for doc in output}
        for page_id, targets in sorted(needed.items()):
            if page_id in present:
                continue
            content = ("续表中间页原文，用于核对从表头到目标行之间的连续关系；空白不表示零。\n"
                       + "\n".join(f"原始行 {index}：{row['text']}"
                                   for index, row in enumerate(raw_pages[page_id]["rows"])))
            if len(auxiliary_ids) >= max_source_pages or len(content) > 10000:
                omitted.append({"page_id": page_id, "reason": "intermediate_source_cap"})
                continue
            output.append(Document(
                id=f"table-bridge:{page_id}", content=content,
                meta={"page_id": page_id, "report_id": raw_pages[page_id]["report_id"],
                      "context_enriched": True, "auxiliary_table_source": True},
            ))
            auxiliary_ids.append(page_id)
            bridges.append({"page_id": page_id, "applies_to": sorted(targets)})
    receipt = {
        "version": "exact-table-sources-v3" if include_intermediate else "exact-table-sources-v2",
        "primary_page_ids": list(primary),
        "auxiliary_page_ids": auxiliary_ids, "source_rows": included, "omitted_sources": omitted,
        "primary_characters": sum(len(doc.content[:10000]) for doc in output[:len(primary)]),
        "auxiliary_characters": sum(len(doc.content[:10000]) for doc in output[len(primary):]),
        "context_hash": fingerprint([(doc.meta["page_id"], doc.content[:10000]) for doc in output]),
        **({"intermediate_sources": bridges} if include_intermediate else {}),
    }
    return output, receipt
