"""Produce a bounded usage receipt from shared logs and process journals."""

import argparse
from collections import Counter
from datetime import datetime

from ragrag.artifacts import write_json
from ragrag.settings import ROOT
from ragrag.usage import read_usage_ledger


def run(args):
    since = datetime.fromisoformat(args.since).timestamp() if args.since else None
    until = datetime.fromisoformat(args.until).timestamp() if args.until else None
    rows, audit = read_usage_ledger(ROOT, start_line=args.start_line, since=since, until=until)
    tokens, kinds, statuses = Counter(), Counter(), Counter()
    for row in rows:
        usage = row.get("usage") or {}
        tokens[row.get("model", "unreported")] += usage.get("total_tokens", 0) or 0
        kinds[row["kind"]] += 1
        statuses[row.get("status", "unreported")] += 1
    result = {"audit": audit, "reported_tokens_by_model": dict(tokens),
              "record_counts_by_kind": dict(kinds), "record_counts_by_status": dict(statuses)}
    write_json(ROOT / args.output, result)
    print({"records": len(rows), "damaged_records": len(audit["damaged_records"]),
           "recovered_journal_events": audit["journal_events_missing_from_shared_log"],
           "reported_tokens_by_model": dict(tokens)}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-line", type=int, default=0)
    parser.add_argument("--since")
    parser.add_argument("--until")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
