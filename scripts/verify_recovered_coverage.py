"""Verify separate recovery receipts resolve the failed original load reports."""

import argparse
import hashlib
import json

from ragrag.artifacts import read_jsonl, write_json
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve earlier coverage receipts")
    coverage_path = ROOT / args.coverage
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    inventory_path = ROOT / args.inventory
    if hashlib.sha256(inventory_path.read_bytes()).hexdigest() != coverage["inventory_sha256"]:
        raise ValueError("Source inventory changed after original coverage verification")
    inventory = {row["report_id"]: row for row in read_jsonl(inventory_path)}
    if coverage["reports"] != len(inventory):
        raise ValueError("Original coverage count differs from inventory")
    folder = ROOT / args.recovery_run
    commitment = json.loads((folder / "commitment.json").read_text(encoding="utf-8"))
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    rows = read_jsonl(folder / "queries.jsonl")
    ids = commitment["report_ids"]
    expected = ids + [ids[-2:][index % len(ids[-2:])] for index in range(20)]
    if [row["report_id"] for row in rows] != expected:
        raise ValueError("Recovery load did not complete its declared sequence")
    if (summary["errors"] or summary["memory_stop"] or summary["completed_queries"] != len(rows)
            or summary["planned_queries"] != len(rows)):
        raise ValueError("Recovery load was incomplete or had errors")
    for row in rows:
        trace, rid = row["trace"], row["report_id"]
        if row.get("error") or not trace.get("recovered_source") or trace.get("status") != "ok":
            raise ValueError("Expected successful retrieval from a verified recovery overlay")
        if trace["report_id"] != rid or trace["source_sha256"] != inventory[rid]["source_sha256"]:
            raise ValueError("Recovered query refers to another original source")
    failed = set(coverage["failed_report_ids"])
    if not failed <= set(ids):
        raise ValueError("Original failed reports were not all recovered and retested")
    receipt_paths = [coverage_path, folder / "commitment.json", folder / "summary.json", folder / "queries.jsonl"]
    write_json(output, {
        "reports": len(inventory), "original_failed_reports": sorted(failed),
        "original_failed_queries": coverage["errors"], "original_coverage_queries": coverage["completed_queries"],
        "recovery_reports": ids, "recovery_queries": len(rows), "recovery_errors": 0,
        "combined_successful_distinct_reports": coverage["successful_distinct_reports"] + len(failed),
        "receipt_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in receipt_paths},
        "boundary": "Completed original disjoint load coverage plus a separate recovered-source retest. "
                    "Original errors remain failures in the original run. Successful loading and retrieval "
                    "do not establish OCR accuracy, answer accuracy, dense indexing or production concurrency.",
    })
    print(json.dumps({"original_errors_retained": coverage["errors"], "recovery_errors": 0,
                      "combined_distinct_reports": len(inventory)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--coverage", required=True)
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--recovery-run", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
