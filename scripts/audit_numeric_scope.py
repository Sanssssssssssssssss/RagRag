"""Replay saved cell selections through explicit statement-scope checks, without API calls."""

import argparse
import json
from collections import Counter

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.settings import ROOT
from ragrag.statement_scope import audit_statement_scope


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = read_jsonl(ROOT / args.cases / "cases.jsonl")
    case_index = {case["id"]: case for case in cases}
    codes = {case["stock_code"] for case in cases}
    raw = {}
    with (ROOT / "data/prepared/cfqa-v4/pages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            page = json.loads(line)
            if page["stock_code"] in codes:
                raw[page["page_id"]] = page
    results, summaries = [], {}
    for answers in args.answers:
        records = read_jsonl(ROOT / answers / "answers.jsonl")
        seen = set()
        for row in records:
            key = row["id"], row["repeat"]
            if key in seen or row["id"] not in case_index:
                raise ValueError("Duplicate or foreign numeric result")
            seen.add(key)
        observations = []
        for row in records:
            if row.get("error"):
                observations.append({"id": row["id"], "repeat": row["repeat"], "error": row["error"]})
                continue
            result = row["result"]
            refs = result.get("selection", {}).get("cells", [])
            audit = audit_statement_scope(case_index[row["id"]]["question"], refs, raw,
                                          result.get("source_page_ids", []))
            observations.append({
                "id": row["id"], "repeat": row["repeat"], "verified_correct": row["verified_correct"],
                "previous_status": result["status"], "scope_audit": audit,
            })
        summaries[answers] = {
            "saved_responses": len(records), "errors": sum("error" in row for row in records),
            "scope_statuses": dict(Counter(row["scope_audit"]["status"] for row in observations if "error" not in row)),
            "correct_selections_blocked": sum(row.get("verified_correct", False)
                                             and row["scope_audit"]["status"] != "verified"
                                             for row in observations),
            "wrong_calculations_blocked": sum(
                row.get("previous_status") == "calculated_from_source_cells"
                and not row.get("verified_correct", False) and row["scope_audit"]["status"] != "verified"
                for row in observations),
            "answers_hash": fingerprint(records),
        }
        results.extend({"answers": answers, **row} for row in observations)
    write_jsonl(output / "results.jsonl", results)
    write_json(output / "summary.json", {
        "case_hash": fingerprint(cases), "runs": summaries,
        "boundary": "Offline replay, not new model calls or an answer improvement. Source-derived exact-cell "
                    "labels are only a diagnostic. Missing visible scope witnesses remain counted as blocks; "
                    "they cannot be promoted to successes by reading hidden source pages.",
    })
    print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--answers", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
