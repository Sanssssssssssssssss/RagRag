"""Remove page hints only for monetary row labels occurring once in their report."""

import argparse
import json
import re
from collections import Counter

from ragrag.archive import ReportArchive
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.settings import ROOT
from ragrag.table_context import cells


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = read_jsonl(ROOT / args.cases / "cases.jsonl")
    audit = json.loads((ROOT / args.contract_audit).read_text(encoding="utf-8"))
    if audit["case_hash"] != fingerprint(cases):
        raise ValueError("The supplied contract audit belongs to different cases")
    contract = {row["id"]: row for row in audit["results"]}
    archive, inventories = ReportArchive(), {}
    try:
        for rid in sorted({case["page_id"].split(":")[0] for case in cases}):
            pages, source = archive.read(rid)
            labels = {}
            for page in pages:
                for index, row in enumerate(page["rows"]):
                    # Count every delimited source row, including alternate table shapes.
                    values = cells(row["text"])
                    if len(values) > 1:
                        labels.setdefault(values[0], []).append({"page_id": page["page_id"], "row": index})
            inventories[rid] = {"source_sha256": source["sha256"], "labels": labels}
    finally:
        archive.close()
    selected, decisions = [], []
    for case in cases:
        rid = case["page_id"].split(":")[0]
        matches = inventories[rid]["labels"].get(case["label"], [])
        unique = matches == [{"page_id": case["page_id"], "row": case["row"]}]
        decisions.append({"id": case["id"], "report_id": rid, "label": case["label"],
                          "occurrences": matches, "selected": unique,
                          "source_sha256": inventories[rid]["source_sha256"]})
        if not unique:
            continue
        question, count = re.subn(r"PDF第\d+页", "", case["question"])
        if count != 1:
            raise ValueError("Expected exactly one physical-page hint in the original question")
        selected.append({**case, "question": question, "original_question": case["question"],
                         "source_label_occurrences": 1})
    if not selected:
        raise ValueError("No uniquely labelled source rows")
    write_jsonl(output / "cases.jsonl", selected)
    write_json(output / "selection.json", {
        "original_cases": len(cases), "original_case_hash": fingerprint(cases),
        "selected_cases": len(selected), "decisions": decisions,
        "operations": dict(Counter(row["operation"] for row in selected)),
        "boundary": "Pre-answer source-only selection: exact row label appears once in the complete report. "
        "Only the physical page hint is removed. No model results select cases. This narrower template task "
        "does not establish correctness for arbitrary ambiguous company questions.",
    })
    write_json(output / "contract-audit.json", {
        "cases": str(output.relative_to(ROOT)), "case_hash": fingerprint(selected),
        "rows": len(selected), "valid": sum(contract[row["id"]]["valid"] for row in selected),
        "results": [contract[row["id"]] for row in selected],
        "parent_audit": args.contract_audit,
        "boundary": "Arithmetic source cells and units are unchanged; only question page hints are removed.",
    })
    print(json.dumps({"original_cases": len(cases), "selected": len(selected),
                      "operations": dict(Counter(row["operation"] for row in selected))}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--contract-audit", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
