"""Build source-only matched consolidated/parent finance cases on exposed company splits."""

import argparse
import json
import re
from collections import Counter, defaultdict

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.cleaning import normalize
from ragrag.numeric_evidence import EvidenceCalculationError, calculate_from_evidence, required_table_pages
from ragrag.settings import ROOT
from ragrag.structure import annotate_pages
from ragrag.table_context import annotate_table_context, cells

LABELS = {"资产总计", "负债合计", "营业收入", "净利润", "经营活动产生的现金流量净额", "现金及现金等价物净增加额"}
SCOPE_TITLE = re.compile(r"^(?:[一二三四五六七八九十\d]+[、.．]?\s*)?(合并|母公司)(?:资产负债|利润|现金流量)表$")


def canonical_label(text):
    return re.sub(r"^[一二三四五六七八九十\d]+[、.．]\s*", "", normalize(text)).split("(")[0].strip()


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "data/prepared/cfqa-v4"
    queries = read_jsonl(data / f"{args.split}.jsonl")
    codes = {query["stock_code"] for query in queries}
    pages = []
    with (data / "pages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            page = json.loads(line)
            if page["stock_code"] in codes:
                pages.append(page)
    raw = {page["page_id"]: page for page in pages}
    annotated = {page["page_id"]: page for page in annotate_table_context(pages)[0]}
    structure = annotate_pages(pages)
    candidates, witnesses = defaultdict(lambda: defaultdict(list)), {}
    for page in sorted(structure, key=lambda item: (item["report_id"], item["page"])):
        by_row = {row["source_row"]: row for row in annotated[page["page_id"]]["rows"]}
        for row in page["rows"]:
            match = SCOPE_TITLE.fullmatch(row["text"]) if row["type"] != "excel" else None
            if match:
                witnesses[page["report_id"]] = {
                    "scope": "consolidated" if match.group(1) == "合并" else "parent",
                    "page_id": page["page_id"], "page": page["page"], "row": row["source_row"], "text": row["text"],
                }
            if row["type"] != "excel":
                continue
            values = cells(row["text"])
            label = canonical_label(values[0])
            scope = row["reporting_scope"]
            witness = witnesses.get(page["report_id"])
            if (label not in LABELS or scope not in {"consolidated", "parent"} or not witness
                    or witness["scope"] != scope or page["page"] - witness["page"] > 3):
                continue
            table_row = by_row.get(row["source_row"])
            if not table_row or not table_row["header_sources"] or not table_row["unit_sources"]:
                continue
            headers = [cells(ref["text"]) for ref in table_row["header_sources"]]
            columns = [index for index in range(1, len(values))
                       if any(len(header) == len(values) and re.fullmatch(
                           rf"{page['year']}年(?:度|12月31日|末)?", header[index]) for header in headers)]
            if len(columns) != 1:
                continue
            reference = {"page_id": page["page_id"], "row": row["source_row"], "column": columns[0]}
            required = sorted(required_table_pages(page["page_id"], table_row, raw))
            try:
                result = calculate_from_evidence({"operation": "lookup", "cells": [reference]}, raw, annotated, required)
            except EvidenceCalculationError:
                continue
            candidates[(page["report_id"], label)][scope].append({
                "stock_code": page["stock_code"], "company": page["company"], "year": page["year"],
                "report_id": page["report_id"], "label": label, "scope": scope,
                "expected_value": result["value"], "expected_unit": result["unit"],
                "expected_cells": [reference], "source_page_ids": required,
                "scope_witness": witness, "source_row": row["text"], "column_labels": result["cells"][0]["column_labels"],
            })
    pairs = []
    for key, scopes in candidates.items():
        if set(scopes) != {"consolidated", "parent"} or any(len(rows) != 1 for rows in scopes.values()):
            continue
        consolidated, parent = scopes["consolidated"][0], scopes["parent"][0]
        if consolidated["expected_unit"] != parent["expected_unit"]:
            continue
        if consolidated["expected_value"] == parent["expected_value"]:
            continue
        pairs.append((key, consolidated, parent))
    pairs.sort(key=lambda pair: fingerprint(["scope-matched-v1", pair[0]]))
    grouped = defaultdict(list)
    for pair in pairs:
        grouped[pair[1]["stock_code"]].append(pair)
    selected = []
    while len(selected) < args.pairs and any(grouped.values()):
        for code in sorted(grouped, key=lambda code: fingerprint(["scope-company-v1", code])):
            if grouped[code] and len(selected) < args.pairs:
                selected.append(grouped[code].pop(0))
    cases = []
    for _, consolidated, parent in selected:
        for source in (consolidated, parent):
            scope_name = "合并财务报表" if source["scope"] == "consolidated" else "母公司财务报表"
            question = (f"{source['company']}{source['year']}年年报，{scope_name}本期的“{source['label']}”是多少？"
                        "请按表内单位给出数值，保留两位小数。")
            cases.append({**source, "id": fingerprint(["scope-case-v1", question])[:20],
                          "question": question, "operation": "lookup",
                          "paired_other_scope_value": (parent if source is consolidated else consolidated)["expected_value"]})
    write_jsonl(output / "cases.jsonl", cases)
    write_json(output / "contract-audit.json", {
        "case_hash": fingerprint(cases), "results": [{"id": case["id"], "valid": True} for case in cases],
        "boundary": "All expected cells passed the existing currency/header/continuation checks before model calls.",
    })
    write_json(output / "commitment.json", {
        "split": args.split, "companies": dict(Counter(case["stock_code"] for case in cases)),
        "eligible_pairs": len(pairs), "selected_pairs": len(selected), "cases": len(cases),
        "case_hash": fingerprint(cases), "labels": sorted(LABELS),
        "boundary": "Source-derived matched cases with explicit financial scope and unequal values. "
                    "Exact short statement titles, unique table rows, period labels and verified units anchor labels. "
                    "No page hints or expected cells enter the public service. Exposed company splits only; "
                    "this diagnostic is not an independent natural-question accuracy benchmark.",
    })
    print(json.dumps({"eligible_pairs": len(pairs), "selected_pairs": len(selected),
                      "cases": len(cases), "companies": len({case["stock_code"] for case in cases})}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--output", required=True)
    parser.add_argument("--pairs", type=int, default=32)
    run(parser.parse_args())
