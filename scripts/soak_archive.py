"""Sequential archive load test with an explicit memory stop and no remote API calls."""

import argparse
import json
import logging
import time

import numpy as np
import psutil

from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.recovered_sources import load_recovery_catalog
from ragrag.retrieval import tokens
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    quality = read_jsonl(ROOT / "runs/longrun-20261021/source-quality-v1/reports.jsonl")
    unavailable = {row["report_id"] for row in quality if row.get("all_content_missing") or row.get("error")}
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    recovered = load_recovery_catalog(ROOT / args.recovered_catalog) if args.recovered_catalog else []
    runtime = ArchiveRetriever(candidate={"rerank": False}, max_loaded_reports=2,
                               aliases_path=ROOT / args.aliases, recovered_manifests=recovered)
    available = set(runtime.archive.reports) - (unavailable - set(runtime.archive.recovered.reports))
    if args.report_ids:
        chosen = json.loads((ROOT / args.report_ids).read_text(encoding="utf-8"))
        if (not isinstance(chosen, list) or not chosen or len(set(chosen)) != len(chosen)
                or not set(chosen) <= available):
            raise ValueError("Explicit load-test IDs must be unique available reports")
    else:
        chosen = sorted(available, key=lambda rid: fingerprint(["archive-soak-v1", rid]))[:args.reports]
    if not chosen:
        runtime.close()
        raise ValueError("Load testing requires at least one available report")
    sequence = [(rid, "distinct_report") for rid in chosen]
    resident = chosen[-2:]
    sequence.extend((resident[number % len(resident)], "resident_report") for number in range(20))
    write_json(output / "commitment.json", {
        "report_ids": chosen, "catalog_identity": runtime.archive.catalog_identity,
        "alias_catalog": args.aliases, "alias_catalog_hash": fingerprint(runtime.archive.alias_manifest),
        "candidate": runtime.candidate, "max_loaded_reports": 2, "stop_rss_mib": args.max_rss_mib,
        "explicit_report_ids": args.report_ids,
        "recovered_catalog": args.recovered_catalog,
        "recovered_catalog_hash": (fingerprint(json.loads((ROOT / args.recovered_catalog).read_text(encoding="utf-8")))
                                   if args.recovered_catalog else None),
        "boundary": "No QA labels or remote model requests. Existing disk and OS caches retained. "
                    "Measures sequential lexical retrieval and load behavior, not end-to-end answer latency.",
    })
    process, records = psutil.Process(), []
    stopped = False
    try:
        with (output / "queries.jsonl").open("w", encoding="utf-8") as stream:
            for number, (rid, phase) in enumerate(sequence, 1):
                meta = runtime.archive.reports[rid]
                question = f"{meta['stock_code']} {meta['year']}年营业收入和净利润"
                started = time.perf_counter()
                try:
                    documents = runtime.search(question)
                    if not documents or any(doc.meta["report_id"] != rid for doc in documents):
                        raise ValueError("Report scope or evidence availability failed")
                    system = runtime.loaded[rid].system
                    cache_hits = {
                        "clean": system.child.pipeline.get_component("lexical").cache_hit,
                        "structured": system.pipeline.get_component("tables").cache_hit,
                        "parent": system.pipeline.get_component("page").cache_hit,
                    }
                    row = {"report_id": rid, "phase": phase, "seconds": time.perf_counter() - started,
                           "disk_index_cache_hits": cache_hits, "trace": runtime.last_trace}
                except Exception as error:
                    row = {"report_id": rid, "phase": phase, "error": type(error).__name__,
                           "seconds": time.perf_counter() - started, "trace": runtime.last_trace}
                row.update(rss_bytes=process.memory_info().rss, token_cache_entries=tokens.cache_info().currsize)
                records.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 20 == 0 or number == len(sequence):
                    print(json.dumps({"completed": number, "total": len(sequence),
                                      "rss_mib": row["rss_bytes"] / 1024**2}), flush=True)
                if row["rss_bytes"] > args.max_rss_mib * 1024**2:
                    stopped = True
                    break
                if len(records) >= 3 and all("error" in item for item in records[-3:]):
                    break
    finally:
        runtime.close()
    summary = {
        "planned_queries": len(sequence), "completed_queries": len(records), "memory_stop": stopped,
        "errors": sum("error" in row for row in records),
        "peak_sampled_rss_mib": max(row["rss_bytes"] for row in records) / 1024**2,
        "final_rss_mib": records[-1]["rss_bytes"] / 1024**2,
        "maximum_loaded_reports": max(row.get("trace", {}).get("loaded_reports", 0) for row in records),
        "maximum_token_cache_entries": max(row["token_cache_entries"] for row in records),
        "phase_latencies": {},
    }
    for phase in ("distinct_report", "resident_report"):
        timings = [row["seconds"] for row in records if row["phase"] == phase]
        if timings:
            summary["phase_latencies"][phase] = {
                "samples": len(timings), "p50_seconds": float(np.median(timings)),
                "p95_seconds": float(np.percentile(timings, 95))}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--reports", type=int, default=384)
    parser.add_argument("--report-ids", help="Explicit JSON list for disjoint archive coverage workers")
    parser.add_argument("--max-rss-mib", type=int, default=1800)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--recovered-catalog")
    run(parser.parse_args())
