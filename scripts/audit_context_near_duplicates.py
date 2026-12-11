"""Inspect near-identical retrieved pages without deleting or merging sources."""

import argparse
import json
import re
from functools import lru_cache
from itertools import combinations

from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    queries = read_jsonl(ROOT / f"data/prepared/cfqa-v4/{args.split}.jsonl")
    rankings = read_jsonl(ROOT / args.retrieval)
    if len(rankings) != len(queries) or {row["id"] for row in rankings} != {row["id"] for row in queries}:
        raise ValueError("Use complete retrieval for the named exposed split")
    needed = {Document.from_dict(doc).meta["page_id"] for row in rankings for doc in row["documents"][:16]}
    pages = {}
    with (ROOT / "data/prepared/cfqa-v4/pages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            page = json.loads(line)
            if page["page_id"] in needed:
                pages[page["page_id"]] = page
    if set(pages) != needed:
        raise ValueError("Retrieved source pages are absent from the raw inventory")

    @lru_cache(maxsize=512)
    def signature(pid):
        text = re.sub(r"\s+", "", "\n".join(
            row["text"] for row in pages[pid]["rows"] if row["type"] not in {"页眉", "页脚"}))
        shingles = frozenset(text[index:index + 3] for index in range(max(0, len(text) - 2)))
        numbers = frozenset(re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?%?", text))
        return text, shingles, numbers

    records, unique = [], {}
    for row in rankings:
        if row.get("error"):
            raise ValueError("Failed retrieval cannot enter this diagnostic")
        ids = [Document.from_dict(doc).meta["page_id"] for doc in row["documents"][:16]]
        pairs = []
        for (a_rank, a), (b_rank, b) in combinations(enumerate(ids, 1), 2):
            if pages[a]["report_id"] != pages[b]["report_id"]:
                continue
            a_text, a_set, a_numbers = signature(a)
            b_text, b_set, b_numbers = signature(b)
            if min(len(a_text), len(b_text)) < 200:
                continue
            intersection = len(a_set & b_set)
            jaccard = intersection / len(a_set | b_set)
            containment = intersection / min(len(a_set), len(b_set))
            if jaccard < args.jaccard and containment < args.containment:
                continue
            key = tuple(sorted((a, b)))
            comparison = {
                "page_ids": list(key), "jaccard": jaccard, "containment": containment,
                "same_number_set": a_numbers == b_numbers,
                "number_set_symmetric_difference": sorted(a_numbers ^ b_numbers),
                "characters": [len(a_text), len(b_text)],
                "raw_page_hashes": {pid: fingerprint(pages[pid]) for pid in key},
            }
            unique[key] = comparison
            pairs.append({"page_ids": [a, b], "ranks": [a_rank, b_rank],
                          "jaccard": jaccard, "containment": containment,
                          "same_number_set": comparison["same_number_set"]})
        records.append({"id": row["id"], "stock_code": row["stock_code"], "pairs": pairs})
    summary = {
        "split": args.split, "questions": len(queries), "retrieval_hash": fingerprint(rankings),
        "thresholds": {"jaccard": args.jaccard, "containment": args.containment, "shingle_characters": 3},
        "questions_with_flagged_pairs": {
            str(k): sum(any(max(pair["ranks"]) <= k for pair in row["pairs"]) for row in records)
            for k in (4, 8, 12, 16)},
        "unique_pairs": len(unique),
        "unique_pairs_with_different_number_sets": sum(not pair["same_number_set"] for pair in unique.values()),
        "boundary": "Raw page text after whitespace and page-edge removal only; source files unchanged. "
                    "A high overlap can connect different periods, scopes, or continued tables. Number-set "
                    "agreement ignores order and is not semantic equivalence. This audit authorizes no deduplication.",
    }
    write_jsonl(output / "queries.jsonl", records)
    write_jsonl(output / "pairs.jsonl", list(unique.values()))
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "dev"], required=True)
    parser.add_argument("--retrieval", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--jaccard", type=float, default=.85)
    parser.add_argument("--containment", type=float, default=.95)
    run(parser.parse_args())
