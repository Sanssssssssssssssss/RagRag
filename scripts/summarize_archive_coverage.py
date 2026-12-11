"""Verify disjoint completed load runs cover the full source inventory."""

import argparse
import hashlib
import json

from ragrag.artifacts import read_jsonl, write_json
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve previous coverage receipts")
    inventory_path = ROOT / args.inventory
    inventory = {row["report_id"]: row for row in read_jsonl(inventory_path)}
    seen, recovered, failed_reports, summaries = set(), set(), set(), {}
    for relative in args.runs:
        folder = ROOT / relative
        commitment = json.loads((folder / "commitment.json").read_text(encoding="utf-8"))
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        ids = commitment["report_ids"]
        rows = read_jsonl(folder / "queries.jsonl")
        expected = ids + [ids[-2:][index % len(ids[-2:])] for index in range(20)]
        if [row["report_id"] for row in rows] != expected:
            raise ValueError("Load run did not complete its declared sequence")
        if summary["completed_queries"] != len(rows) or summary["planned_queries"] != len(rows):
            raise ValueError("Load summary count differs from completed trace")
        if seen.intersection(ids):
            raise ValueError("Distinct-report coverage runs overlap")
        failures = [row for row in rows if row.get("error")]
        if summary["errors"] != len(failures):
            raise ValueError("Recorded error count differs from query traces")
        if summary["memory_stop"] or (failures and not args.allow_source_failures):
            raise ValueError("Coverage run has failures or hit its memory limit")
        failed_reports.update(row["report_id"] for row in failures)
        for row in rows:
            trace, rid = row["trace"], row["report_id"]
            if trace["report_id"] != rid or trace["source_sha256"] != inventory[rid]["source_sha256"]:
                raise ValueError("Report identity or original source hash differs")
            if trace.get("recovered_source"):
                recovered.add(rid)
        seen.update(ids)
        summaries[relative] = {
            "distinct_reports": len(ids), **summary,
            "commitment_sha256": hashlib.sha256((folder / "commitment.json").read_bytes()).hexdigest(),
            "trace_sha256": hashlib.sha256((folder / "queries.jsonl").read_bytes()).hexdigest(),
            "failed_queries": failures,
        }
    if seen != set(inventory):
        raise ValueError("The combined load runs do not cover the complete report inventory")
    missing_bodies = {rid for rid, row in inventory.items() if row["all_content_missing"]}
    if recovered != missing_bodies:
        raise ValueError("Recovered coverage differs from originally missing-body reports")
    write_json(output, {
        "inventory_sha256": hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
        "reports": len(inventory), "original_source_reports": len(seen - recovered),
        "recovered_source_reports": sorted(recovered),
        "completed_queries": sum(row["completed_queries"] for row in summaries.values()),
        "errors": sum(row["errors"] for row in summaries.values()), "runs": summaries,
        "failed_report_ids": sorted(failed_reports), "successful_distinct_reports": len(seen - failed_reports),
        "all_reports_retrieved_successfully": not failed_reports,
        "boundary": "Three concurrent disjoint archive workers plus a separate recovered-source worker. "
                    "Each retained at most two reports. This proves complete report-attempt coverage; "
                    "failed report IDs remain failures and require separate recovery receipts. "
                    "It does not prove all-question correctness, single-process full coverage, "
                    "production concurrency, dense retrieval, or cold-start end-to-end latency.",
    })
    print(json.dumps({
        "reports": len(inventory), "recovered_reports": len(recovered),
        "completed_queries": sum(row["completed_queries"] for row in summaries.values()),
        "errors": sum(row["errors"] for row in summaries.values()),
        "failed_report_ids": sorted(failed_reports), "worker_peak_sampled_rss_mib": {
            name: row["peak_sampled_rss_mib"] for name, row in summaries.items()},
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-source-failures", action="store_true",
                        help="Report complete attempted coverage while retaining failed report IDs")
    run(parser.parse_args())
