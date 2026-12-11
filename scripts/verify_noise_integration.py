"""Paired real ArchiveRetriever calls for the fixed, opt-in repeated-field policy."""

import argparse
import hashlib
import json
import logging
import statistics
import time
from collections import defaultdict

import offline_network

offline_network.block_network()

from ragrag.archive import ArchiveRetriever  # noqa: E402
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl  # noqa: E402
from ragrag.metrics import retrieval_metrics  # noqa: E402
from ragrag.settings import ROOT  # noqa: E402


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = read_jsonl(ROOT / args.cases)
    write_jsonl(output / "cases.jsonl", cases)
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    write_json(output / "commitment.json", {
        "cases_hash": fingerprint(cases), "case_source": args.cases,
        "core_weight": 8, "original_weight": 1, "original_reserved_top8": 2,
        "default_policy": "none", "candidate_policy": "repeated-fields",
        "boundary": "Integration replay after selecting weight on selection companies. Exposed synthetic "
                    "development inputs; no new unseen benchmark. Two real retrievers, original scope retained. "
                    "No new weight selection, labels unchanged, no generator or provider calls.",
    })
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    runtimes = {name: ArchiveRetriever(aliases_path=ROOT / args.aliases,
                                     candidate={"rerank": False, "query_views": policy}, edge_policy="facts")
                for name, policy in [("baseline", "none"), ("views", "repeated-fields")]}
    rows = []
    try:
        with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
            for n, case in enumerate(cases, 1):
                row = {"id": case["id"], "base_id": case["base_id"], "kind": case["kind"],
                       "split": case["split"], "expected_report": case["report_id"]}
                for name in (["baseline", "views"] if n % 2 else ["views", "baseline"]):
                    start = time.perf_counter()
                    runtime = runtimes[name]
                    docs = runtime.search(case["question"])
                    trace = runtime.last_trace
                    row[name] = {"report_id": trace.get("report_id", ""),
                                 "milliseconds": 1000*(time.perf_counter()-start),
                                 "metrics": retrieval_metrics([d.meta["page_id"] for d in docs], case["gold_pages"]),
                                 "ranking_hash": fingerprint([(d.meta["page_id"], d.score) for d in docs]),
                                 "pages": [d.meta["page_id"] for d in docs[:8]],
                                 "query_views": trace.get("query_views"), "scope": trace.get("scope")}
                rows.append(row)
                view = row["views"]["query_views"] or {}
                if view.get("applied"):
                    assert set(row["baseline"]["pages"][:2]) <= set(row["views"]["pages"])
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                if n % 150 == 0 or n == len(cases):
                    stream.flush()
                    print(json.dumps({"completed": n, "total": len(cases)}), flush=True)
    finally:
        for runtime in runtimes.values():
            runtime.close()
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"]+":"+row["kind"]].append(row)
    summary = {"cases": len(rows), "groups": {}, "network_attempts": offline_network.ATTEMPTS,
               "api_usage_unchanged": before == hashlib.sha256(ledger.read_bytes()).hexdigest(),
               "api_usage_sha256": before,
               "scope_disagreements": sum(r["baseline"]["report_id"] != r["views"]["report_id"] for r in rows),
               "wrong_reports": sum(bool(r["views"]["report_id"]) and r["views"]["report_id"] != r["expected_report"]
                                    for r in rows),
               "timing_boundary": "Paired sequential local calls; shared disk cache and other local jobs, not load test."}
    for key, group in groups.items():
        summary["groups"][key] = {"cases": len(group),
            "baseline_recall@8": statistics.mean(r["baseline"]["metrics"]["recall@8"] for r in group),
            "views_recall@8": statistics.mean(r["views"]["metrics"]["recall@8"] for r in group),
            "applied": sum(bool((r["views"]["query_views"] or {}).get("applied")) for r in group),
            "unresolved": sum(not r["views"]["report_id"] for r in group),
            "improved": sum(r["views"]["metrics"]["recall@8"] > r["baseline"]["metrics"]["recall@8"] for r in group),
            "declined": sum(r["views"]["metrics"]["recall@8"] < r["baseline"]["metrics"]["recall@8"] for r in group),
            "ranking_changed": sum(r["views"]["ranking_hash"] != r["baseline"]["ranking_hash"] for r in group),
            "fusion_head_displacements": sum(len(((r["views"]["query_views"] or {}).get("retention") or {})
                                                 .get("fusion_head_pages_displaced", [])) for r in group),
            "baseline_p50_ms": statistics.median(r["baseline"]["milliseconds"] for r in group),
            "views_p50_ms": statistics.median(r["views"]["milliseconds"] for r in group)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    assert summary["api_usage_unchanged"] and not summary["network_attempts"]
    assert not summary["scope_disagreements"] and not summary["wrong_reports"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--cases", default="runs/offline-research-20261023/noise-v1/cases.jsonl")
    parser.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    run(parser.parse_args())
