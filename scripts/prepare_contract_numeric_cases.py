"""Source-derived contract-classification cases, restricted to exposed companies."""

import argparse
import json
from collections import Counter, defaultdict

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.numeric_evidence import EvidenceCalculationError, calculate_from_evidence, required_table_pages
from ragrag.settings import ROOT
from ragrag.table_context import annotate_table_context, cells, is_header_row


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "data/prepared/cfqa-v4"
    codes = {row["stock_code"]: split for split in ("train", "dev")
             for row in read_jsonl(data / f"{split}.jsonl")}
    pages = []
    with (data / "pages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            page = json.loads(line)
            if page["stock_code"] in codes:
                pages.append(page)
    raw = {page["page_id"]: page for page in pages}
    annotated = {page["page_id"]: page for page in
                 annotate_table_context(pages, contract_headers=True)[0]}
    tables, changed_headers = defaultdict(list), []
    for page in pages:
        for index, row in enumerate(page["rows"]):
            if (row["type"] == "excel" and is_header_row(row["text"], contract_headers=True)
                    and not is_header_row(row["text"])):
                changed_headers.append({"page_id": page["page_id"], "row": index, "text": row["text"]})
        for row in annotated[page["page_id"]]["rows"]:
            if row.get("context_kind") != "table_data" or not row["header_sources"]:
                continue
            header = row["header_sources"][0]
            if not header["text"].startswith("合同分类"):
                continue
            values, headings = cells(row["text"]), cells(header["text"])
            if (len(values) != len(headings) or headings.count("合计") != 1
                    or not values[0] or any(word in values[0] for word in
                    ("类型", "分类", "合计", "小计", "其中", "地区", "市场"))):
                continue
            reference = {"page_id": page["page_id"], "row": row["source_row"],
                         "column": headings.index("合计")}
            required = sorted(required_table_pages(page["page_id"], row, raw))
            try:
                calculate_from_evidence({"operation": "lookup", "cells": [reference]}, raw, annotated, required)
            except EvidenceCalculationError:
                continue
            tables[row["table_id"]].append((page, values[0], reference, required))
    cases = []
    for table, entries in sorted(tables.items()):
        chosen = entries[:2]
        jobs = [("lookup", [entry]) for entry in chosen]
        if len(chosen) == 2 and chosen[0][1] != chosen[1][1]:
            jobs.append(("difference", chosen))
        for operation, operands in jobs:
            page = operands[0][0]
            refs = [entry[2] for entry in operands]
            sources = sorted({pid for entry in operands for pid in entry[3]})
            plan = {"operation": operation, "cells": refs}
            result = calculate_from_evidence(plan, raw, annotated, sources)
            addresses = "、".join(f"PDF第{raw[pid]['page']}页" for pid in
                                  dict.fromkeys(ref["page_id"] for ref in refs))
            labels = [entry[1] for entry in operands]
            request = (f"“{labels[0]}”的合计金额是多少" if operation == "lookup" else
                       f"“{labels[0]}”的合计金额减去“{labels[1]}”的合计金额是多少")
            question = (f"{page['company']}{page['year']}年年报{addresses}的合同分类表中，"
                        f"{request}？只取“合计”列，按表内单位保留两位小数。")
            cases.append({
                "id": fingerprint(["contract-header-v1", table, operation, refs])[:20],
                "stock_code": page["stock_code"], "report_id": page["report_id"],
                "company_split": codes[page["stock_code"]], "question": question, "operation": operation,
                "expected_value": result["value"], "expected_unit": result["unit"],
                "expected_cells": refs, "source_page_ids": sources,
            })
    write_jsonl(output / "cases.jsonl", cases)
    write_json(output / "summary.json", {
        "cases": len(cases), "case_hash": fingerprint(cases), "changed_headers": changed_headers,
        "companies": dict(Counter(row["stock_code"] for row in cases)),
        "splits": dict(Counter(row["company_split"] for row in cases)),
        "boundary": "Source-derived capability diagnostics on already exposed train/dev companies. "
                    "No test questions or companies used. Expected values are computed from retained archive "
                    "cells with explicit currency/header checks, not independently transcribed PDF gold labels.",
    })
    print(json.dumps({"cases": len(cases), "headers": len(changed_headers),
                      "companies": len({row["stock_code"] for row in cases})}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
