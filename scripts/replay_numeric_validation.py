"""Check a saved nonmonetary counterexample set and retained successful calculations."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.numeric_evidence import EvidenceCalculationError, calculate_from_evidence
from ragrag.settings import ROOT
from ragrag.table_context import annotate_table_context


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve earlier validation receipts")
    audit = json.loads((ROOT / args.counterexamples).read_text(encoding="utf-8"))
    runtime = ROOT / audit["calculator_source_runtime"]
    if hashlib.sha256((runtime / "src/ragrag/numeric_evidence.py").read_bytes()).hexdigest() != audit["calculator_source_hash"]:
        raise ValueError("Recorded baseline calculator changed")
    raw = {page["page_id"]: page for page in read_jsonl(ROOT / "data/prepared/cfqa-v4/pages.jsonl")}
    annotated = {}

    def annotations(contract):
        if contract not in annotated:
            annotated[contract] = {
                page["page_id"]: page for page in annotate_table_context(
                    list(raw.values()), contract_headers=contract)[0]}
        return annotated[contract]

    examples = []
    for row in audit["accepted_nonmonetary_cells"]:
        pid = row["cell"]["page_id"]
        if fingerprint(raw[pid]) != row["source_hash"]:
            raise ValueError("Counterexample raw page changed")
        try:
            result = calculate_from_evidence(
                {"operation": "lookup", "cells": [row["cell"]]}, raw, annotations(False), row["source_pages"])
            examples.append({"cell": row["cell"], "status": "unexpectedly_accepted", "result": result})
        except EvidenceCalculationError as error:
            examples.append({"cell": row["cell"], "status": (
                "rejected_non_currency" if "non-currency" in str(error) else "rejected_other"), "reason": str(error)})
    summaries = {}
    for relative in args.answers:
        folder = ROOT / relative
        commitment = json.loads((folder / "commitment.json").read_text(encoding="utf-8"))
        records = read_jsonl(folder / "answers.jsonl")
        changes, checked = [], 0
        for row in records:
            if not row.get("verified_correct"):
                continue
            previous = row["result"]
            checked += 1
            try:
                result = calculate_from_evidence(
                    previous["selection"], raw, annotations(commitment.get("contract_headers", False)),
                    previous["source_page_ids"])
                differences = {
                    key: {"previous": previous.get(key), "current": result.get(key)}
                    for key in ("value", "unit", "currency", "operation", "cells")
                    if previous.get(key) != result.get(key)}
                if differences:
                    changes.append({"id": row["id"], "repeat": row["repeat"], "changes": differences})
            except Exception as error:
                changes.append({"id": row["id"], "repeat": row["repeat"],
                                "error": type(error).__name__, "reason": str(error)})
        summaries[relative] = {
            "answer_hash": fingerprint(records), "previous_strict_passes": checked,
            "unchanged": checked - len(changes), "changed": changes}
    write_json(output, {
        "counterexample_source": args.counterexamples,
        "counterexample_outcomes": dict(Counter(row["status"] for row in examples)),
        "counterexamples": examples, "retained_runs": summaries,
        "calculator_source_hash": hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "src/ragrag/numeric_evidence.py").read_bytes()).hexdigest(),
        "boundary": "Offline replay of saved cell selections; no generation rerun and no historical scores "
                    "overwritten. Unchanged previously strict passes do not validate arbitrary future selections.",
    })
    print(json.dumps({
        "counterexamples": dict(Counter(row["status"] for row in examples)),
        "retained": {name: {key: value for key, value in data.items() if key not in {"answer_hash", "changed"}}
                     for name, data in summaries.items()},
        "changed": sum(len(data["changed"]) for data in summaries.values()),
    }), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--counterexamples", required=True)
    parser.add_argument("--answers", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
