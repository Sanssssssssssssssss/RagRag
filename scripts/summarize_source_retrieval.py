"""Summarize paired source diagnostics with explicit eligible denominators."""

import argparse
import hashlib
import json
from collections import Counter

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve previous diagnostic summaries")
    cases, receipts = {}, {}
    for relative in args.cases:
        path = ROOT / relative
        receipts[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        for case in json.loads(path.read_text(encoding="utf-8")):
            if case["id"] in cases:
                raise ValueError("Case identifiers must be distinct")
            cases[case["id"]] = case
    rows = []
    for relative in args.runs:
        path = ROOT / relative / "results.jsonl"
        receipts[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
        batch = list(read_jsonl(path))
        ids = {row["id"] for row in batch}
        commitment_path = path.with_name("commitment.json")
        commitment = json.loads(commitment_path.read_text(encoding="utf-8"))
        if commitment["case_hash"] != fingerprint([case for cid, case in cases.items() if cid in ids]):
            raise ValueError("Committed source cases differ from the supplied case inventory")
        receipts[str(commitment_path.relative_to(ROOT))] = hashlib.sha256(
            commitment_path.read_bytes()).hexdigest()
        rows.extend(row for row in batch if not args.variants or row["variant"] in args.variants)
    counts = Counter((row["variant"], row["mode"], row["id"]) for row in rows)
    if any(count != 1 for count in counts.values()):
        raise ValueError("Repeated result keys are not independent observations")
    arms = sorted({(row["variant"], row["mode"]) for row in rows})
    if not arms or set(counts) != {(variant, mode, cid) for variant, mode in arms for cid in cases}:
        raise ValueError("Every source arm must contain every committed case, including errors")
    if any(row["report_id"] != cases[row["id"]]["report_id"] for row in rows):
        raise ValueError("Result report identity changed")
    for row in rows:
        if "error" not in row and (
            set(row["literal_tokens_in_context"]) != set(cases[row["id"]].get("raw_values", []))
            or len(row["required_groups_visible"]) != len(cases[row["id"]].get("required_groups", []))
        ):
            raise ValueError("Result fact checks differ from the committed case")
    summary = {}
    for variant, mode in arms:
        selected = [row for row in rows if (row["variant"], row["mode"]) == (variant, mode)]
        numeric = [row for row in selected if cases[row["id"]].get("raw_values")]
        groups = [row for row in selected if cases[row["id"]].get("required_groups")]
        summary[f"{variant}/{mode}"] = {
            "queries": len(selected),
            "errors": sum("error" in row for row in selected),
            "reference_pages_visible": {
                "passed": sum(row.get("gold_pages_in_context", False) for row in selected),
                "eligible": len(selected),
            },
            "required_strings_visible": {
                "passed": sum("error" not in row and all(row["required_groups_visible"]) for row in groups),
                "eligible": len(groups),
            },
            "literal_reference_numbers_visible": {
                "passed": sum("error" not in row and all(row["literal_tokens_in_context"].values())
                              for row in numeric),
                "eligible": len(numeric),
            },
        }
    write_json(output, {
        "unique_cases": len(cases), "reports": len({case["report_id"] for case in cases.values()}),
        "total_queries": len(rows), "selected_variants": args.variants,
        "arms": summary, "receipt_sha256": receipts,
        "boundary": "Source-derived retrieval diagnostics, not generated-answer accuracy. Execution errors "
                    "remain in their eligible denominator. Required string matching may miss equivalent "
                    "traditional/simplified Chinese. Numeric visibility does not establish column, period, "
                    "sign interpretation or correctness. Repeated modes are not independent case samples.",
    })
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", nargs="+", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--variants", nargs="+", help="Restrict the summary to explicitly named source arms")
    run(parser.parse_args())
