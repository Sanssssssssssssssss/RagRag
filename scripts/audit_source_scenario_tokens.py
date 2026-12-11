"""Replay only the literal-token metric; keep all original response scores."""

import argparse
import json

from benchmark_source_scenarios import raw_token_present

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve previous metric audits")
    audit = {}
    for directory in args.runs:
        rows = read_jsonl(ROOT / directory / "answers.jsonl")
        changes, remaining = [], []
        for row in rows:
            answer = row.get("result", {})
            cited = answer.get("citations", [])
            text = "\n".join(e["text"] for e in answer.get("evidence", []) if e["page_id"] in cited)
            old = row.get("raw_tokens_in_cited_sources", {})
            new = {value: raw_token_present(value, text) for value in old}
            identity = {key: row[key] for key in ("id", "variant", "repeat")}
            if old != new:
                changes.append({**identity, "old": old, "new": new})
            if new and not all(new.values()):
                remaining.append(identity)
        audit[directory] = {
            "answers_hash": fingerprint(rows), "boundary_corrections": changes,
            "remaining_incomplete_raw_tokens": remaining,
        }
    write_json(output, {
        "runs": audit, "policy": "literal-numeric-boundary-v2",
        "boundary": "Offline metric audit only. No responses rerun or replaced. Raw-token absence does not "
                    "itself prove factual error; source structure and unit headers still matter.",
    })
    print(json.dumps({name: {"corrections": len(row["boundary_corrections"]),
                            "remaining": len(row["remaining_incomplete_raw_tokens"])}
                      for name, row in audit.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
