"""Check retained synthetic scenarios against the current calculator's explicit unit contract."""

import argparse
from decimal import Decimal

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.numeric_evidence import EvidenceCalculationError, calculate_from_evidence
from ragrag.settings import ROOT
from ragrag.table_context import annotate_table_context


def run(args):
    cases = read_jsonl(ROOT / args.cases / "cases.jsonl")
    codes = {row["stock_code"] for row in cases}
    raw = {page["page_id"]: page for page in read_jsonl(ROOT / "data/prepared/cfqa-v4/pages.jsonl")
           if page["stock_code"] in codes}
    annotated = {page["page_id"]: page for page in annotate_table_context(
        list(raw.values()), contract_headers=args.contract_headers)[0]}
    results = []
    for case in cases:
        plan = {"operation": case["operation"], "cells": case["expected_cells"],
                "target_unit": case["expected_unit"] if case["operation"] == "convert" else ""}
        row = {"id": case["id"], "question": case["question"], "valid": False}
        try:
            result = calculate_from_evidence(plan, raw, annotated, case["source_page_ids"])
            row["valid"] = result["unit"] == case["expected_unit"] and Decimal(result["value"]) == Decimal(case["expected_value"])
            if not row["valid"]:
                row["error"] = "Expected value or unit differs from the current contract"
        except EvidenceCalculationError as error:
            row["error"] = str(error)
        results.append(row)
    receipt = {
        "cases": args.cases, "case_hash": fingerprint(cases), "rows": len(results),
        "contract_headers": args.contract_headers,
        "valid": sum(row["valid"] for row in results), "results": results,
        "boundary": "Post-hoc task-contract audit. Preserve original benchmark denominators and scores; "
        "any eligible-only statistic is secondary. A non-currency ratio can be mathematically meaningful "
        "while lying outside the implemented monetary-cell contract.",
    }
    write_json(ROOT / args.output, receipt)
    print({key: receipt[key] for key in ("rows", "valid")}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--contract-headers", action="store_true")
    run(parser.parse_args())
