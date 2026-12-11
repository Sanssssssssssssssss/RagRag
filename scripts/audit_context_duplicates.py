"""Measure exact page redundancy in exposed frozen rankings without model calls."""

import argparse
import json
import sqlite3

from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.optimization import paired_company_bootstrap, result_row, summarize
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    inventory = ROOT / args.inventory
    finished = json.loads((inventory / "summary.json").read_text(encoding="utf-8"))
    if finished["errors"]:
        raise ValueError("The complete duplicate inventory has source errors")
    commitment = json.loads((inventory / "commitment.json").read_text(encoding="utf-8"))
    threshold = commitment["minimum_body_characters"]
    queries = read_jsonl(ROOT / f"data/prepared/cfqa-v4/{args.split}.jsonl")
    raw = read_jsonl(ROOT / args.retrieval)
    lookup = {row["id"]: row for row in raw}
    if len(lookup) != len(raw) or set(lookup) != {query["id"] for query in queries}:
        raise ValueError("Retrieval and exposed question split differ")
    connection = sqlite3.connect((inventory / "page-identities.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    cached, before, after, results = {}, [], [], []
    try:
        for query in queries:
            row = lookup[query["id"]]
            if row.get("error") or row["question"] != query["question"]:
                raise ValueError("Frozen retrieval contains a failed or changed query")
            pages = [Document.from_dict(doc).meta["page_id"] for doc in row["documents"]]
            if len(set(pages)) != len(pages):
                raise ValueError("Expected unique physical pages before content deduplication")
            signatures = []
            for pid in pages:
                if pid not in cached:
                    record = connection.execute(
                        "SELECT report_id, digest, characters FROM pages WHERE page_id=?", (pid,)).fetchone()
                    if record is None:
                        raise ValueError("Retrieved page is absent from the source inventory")
                    cached[pid] = record[:2] if record[2] >= threshold else ("short_page", pid)
                signatures.append(cached[pid])
            seen, retained, excluded = set(), [], []
            for pid, key in zip(pages, signatures, strict=True):
                if key in seen:
                    excluded.append(pid)
                else:
                    retained.append(pid)
                    seen.add(key)
            before.append(result_row(query, pages))
            after.append(result_row(query, retained))
            results.append({
                "id": query["id"], "stock_code": query["stock_code"], "excluded_page_ids": excluded,
                "before": pages, "after": retained,
                "duplicate_slots": {str(k): len(signatures[:k]) - len(set(signatures[:k]))
                                    for k in (4, 8, 12, 16)},
            })
    finally:
        connection.close()
    summary = {
        "split": args.split, "questions": len(queries), "inventory": args.inventory,
        "retrieval": args.retrieval, "retrieval_hash": fingerprint(raw),
        "questions_with_duplicate_slots": {str(k): sum(row["duplicate_slots"][str(k)] > 0 for row in results)
                                          for k in (4, 8, 12, 16)},
        "total_duplicate_slots": {str(k): sum(row["duplicate_slots"][str(k)] for row in results)
                                  for k in (4, 8, 12, 16)},
        "control": summarize(before), "same_report_exact_dedup": summarize(after),
        "paired_company_bootstrap": paired_company_bootstrap(before, after),
        "boundary": "Offline replay of exact cleaned original-source page identities within one report. "
                    "Cross-company and cross-year identities are never merged. Labels remain physical page IDs; "
                    "equivalent text on another page receives no extra relevance credit. No answer accuracy claim.",
    }
    write_jsonl(output / "queries.jsonl", results)
    write_json(output / "summary.json", summary)
    print(json.dumps({key: summary[key] for key in (
        "questions", "questions_with_duplicate_slots", "total_duplicate_slots", "paired_company_bootstrap")}),
        flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", required=True)
    parser.add_argument("--retrieval", required=True)
    parser.add_argument("--split", choices=["train", "dev"], required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
