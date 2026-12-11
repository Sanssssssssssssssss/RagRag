"""Separate exact-source passes, wrong values, alternative sources, and refusals."""

import argparse
import json
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation

import numpy as np

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.settings import ROOT


def category(row, case):
    if row.get("error"):
        return "execution_error"
    if row["verified_correct"]:
        return "strict_source_pass"
    result = row["result"]
    if result.get("status") != "calculated_from_source_cells":
        return "refused_or_blocked"
    try:
        same_value = (Decimal(result["value"]) == Decimal(case["expected_value"])
                      and result["unit"] == case["expected_unit"])
    except (KeyError, InvalidOperation, TypeError):
        same_value = False
    return "same_value_different_source_needs_review" if same_value else "returned_wrong_value_or_unit"


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve earlier numeric summaries")
    cases = read_jsonl(ROOT / args.cases / "cases.jsonl")
    index = {case["id"]: case for case in cases}
    if len(index) != len(cases):
        raise ValueError("Duplicate case IDs")
    summaries = {}
    for relative in args.answers:
        folder = ROOT / relative
        commitment = json.loads((folder / "commitment.json").read_text(encoding="utf-8"))
        if commitment["case_hash"] != fingerprint(cases):
            raise ValueError("Cases differ from the recorded experiment")
        rows = read_jsonl(folder / "answers.jsonl")
        expected = {(case["id"], repeat) for case in cases for repeat in range(commitment["repetitions"])}
        keys = [(row["id"], row["repeat"]) for row in rows]
        if len(set(keys)) != len(keys) or set(keys) != expected:
            raise ValueError("Run is incomplete or contains unexpected responses")
        grouped = defaultdict(Counter)
        observations = []
        for row in rows:
            outcome = category(row, index[row["id"]])
            grouped[row["stock_code"]][outcome] += 1
            result = row.get("result", {})
            observations.append({
                "id": row["id"], "repeat": row["repeat"], "category": outcome,
                "expected_value": index[row["id"]]["expected_value"],
                "returned_value": result.get("value"), "status": result.get("status"),
                "scope_status": result.get("statement_scope", {}).get("status"),
                "added_statement_pages": (len((result.get("statement_context") or {}).get("added_page_ids", []))
                                          if not row.get("error") else None),
                "source_pages": len(result.get("source_page_ids", [])) if not row.get("error") else None,
                "context_characters": result.get("context_characters"),
                "seconds": result.get("total_seconds"), "usage": result.get("usage"),
            })
        counts = Counter(row["category"] for row in observations)
        distributions = {}
        for key in ("added_statement_pages", "source_pages", "context_characters", "seconds"):
            values = [row[key] for row in observations if row[key] is not None]
            if values:
                distributions[key] = dict(zip(
                    ("p50", "p95", "max"), map(float, np.percentile(values, [50, 95, 100])), strict=True))
                distributions[key]["observations"] = len(values)
        summaries[relative] = {
            "answers_hash": fingerprint(rows), "calls": len(rows), "counts": dict(counts),
            "per_company_counts": dict(grouped), "distributions": distributions,
            "reported_success_tokens": sum((row["usage"] or {}).get("total_tokens", 0) for row in observations),
            "settings": {key: commitment.get(key) for key in (
                "model", "honor_pdf_page", "selection_profile", "verify_statement_scope",
                "include_statement_pages", "contract_headers", "statement_context_limit",
                "statement_context_policy", "include_scope_ranges", "index_table_columns")},
            "observations": observations,
        }
    write_json(output, {
        "cases": args.cases, "case_hash": fingerprint(cases), "runs": summaries,
        "boundary": "Source-derived template diagnostics, not unrestricted natural-question accuracy. "
                    "Exact-source passes retain the original benchmark definition. A correct amount from "
                    "another cell is not silently upgraded. Reported successful tokens exclude failed attempts.",
    })
    print(json.dumps({name: {key: value for key, value in summary.items()
                            if key not in {"observations", "per_company_counts", "settings"}}
                      for name, summary in summaries.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--answers", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
