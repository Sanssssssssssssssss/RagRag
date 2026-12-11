"""Measure metadata-routed archive retrieval against the global lexical control."""

import argparse
import json
import logging
import os
import time

import numpy as np
import psutil

from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.optimization import paired_company_bootstrap, result_row, summarize
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "data/prepared/cfqa-v4"
    queries = read_jsonl(data / f"{args.split}.jsonl")
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    report_hashes = {report["report_id"]: report["sha256"] for report in manifest["reports"]}
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    started = time.perf_counter()
    runtime = ArchiveRetriever(max_loaded_reports=args.cache_reports,
                               candidate={"rerank": args.rerank, "name": (
                                   "report_scoped_strict_blend30" if args.rerank else "report_scoped_strict_lexical")},
                               preserve_numeric_tokens=args.repair_numbers,
                               aliases_path=ROOT / args.aliases if args.aliases else None,
                               edge_policy=args.edge_policy)
    startup_seconds = time.perf_counter() - started
    process = psutil.Process()
    write_json(output / "commitment.json", {
        "pid": os.getpid(), "dataset": "cfqa-v4", "split": args.split, "queries_hash": fingerprint(queries),
        "candidate": runtime.candidate, "available_reports": len(runtime.archive.reports),
        "catalog_hash": fingerprint(runtime.archive.reports), "repair_numbers": args.repair_numbers,
        "max_loaded_reports": args.cache_reports,
        "edge_policy": args.edge_policy,
        "alias_catalog": args.aliases, "alias_catalog_hash": fingerprint(runtime.archive.alias_manifest),
        "boundary": "Local BM25 statistics differ from global-corpus IDF. Query scope uses only original question "
                    "entities. Existing disk and provider caches are retained; latency is mixed-cache, not cold.",
    })
    rows, elapsed, memory = [], [], []
    try:
        with (output / f"{args.split}.jsonl").open("w", encoding="utf-8") as stream:
            for number, query in enumerate(queries, 1):
                started = time.perf_counter()
                error = None
                try:
                    docs = runtime.search(query["question"])
                    trace = dict(runtime.last_trace)
                    if trace["status"] != "ok":
                        error = trace["status"]
                    elif trace["source_sha256"] != report_hashes.get(trace["report_id"]):
                        raise ValueError("Archive report differs from the benchmark's source version")
                except Exception as exception:
                    docs, trace, error = [], dict(runtime.last_trace), type(exception).__name__
                seconds = time.perf_counter() - started
                row = {**result_row(query, [doc.meta["page_id"] for doc in docs]),
                       "question": query["question"], "gold_pages": query["gold_pages"],
                       "trace": trace, "retrieval_seconds": seconds, "error": error}
                stream.write(json.dumps({**row, "documents": [doc.to_dict() for doc in docs]},
                                        ensure_ascii=False) + "\n")
                stream.flush()
                rows.append(row)
                elapsed.append(seconds)
                memory.append(process.memory_info().rss)
                if number % 25 == 0 or number == len(queries):
                    print(json.dumps({"archive_queries": number, "total": len(queries),
                                      "loaded_reports": len(runtime.loaded)}), flush=True)
        memory_info = process.memory_info()
        receipt = {
            **summarize(rows), "errors": sum(bool(row["error"]) for row in rows),
            "startup_seconds": startup_seconds, "retrieval_p50_seconds": float(np.median(elapsed)),
            "retrieval_p95_seconds": float(np.percentile(elapsed, 95)),
            "peak_sampled_rss_bytes": max(memory),
            "process_peak_working_set_bytes": getattr(memory_info, "peak_wset", None),
            "maximum_loaded_reports": max(row["trace"].get("loaded_reports", 0) for row in rows),
            "maximum_loaded_pages": max(row["trace"].get("loaded_pages", 0) for row in rows),
        }
    finally:
        runtime.close()
    control_path = ROOT / args.control if args.control else None
    if control_path is None and args.split in {"train", "dev"}:
        control_path = (ROOT / "runs/longrun-20261021/lexical-rerank-train-v1/strict_original_blend30/train.jsonl"
                        if args.split == "train" else
                        ROOT / "runs/longrun-20261021/lexical-dev-v1/strict_original_blend30/dev.jsonl")
    if control_path is not None:
        control = read_jsonl(control_path)
        if {row["id"] for row in control} != {row["id"] for row in rows}:
            raise ValueError("Retrieval control belongs to another question inventory")
        write_json(output / "comparison.json", {
            "control_source": str(control_path.relative_to(ROOT)),
            "control": summarize(control), "archive": receipt,
            "paired_company_bootstrap": paired_company_bootstrap(control, rows),
        })
    write_json(output / "summary.json", receipt)
    print(json.dumps({key: value for key, value in receipt.items() if key != "per_company"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "dev", "test"], default="train")
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--control", help="Optional frozen retrieval results with the same question inventory")
    parser.add_argument("--output", default="runs/longrun-20261021/archive-train-v1")
    parser.add_argument("--cache-reports", type=int, default=2)
    parser.add_argument("--repair-numbers", action="store_true")
    parser.add_argument("--aliases", help="Source-bound alias catalog JSON")
    parser.add_argument("--edge-policy", choices=["legacy", "facts", "conservative"], default="legacy")
    run(parser.parse_args())
