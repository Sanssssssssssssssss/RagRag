"""Frozen train/dev sweep of source chunk length, overlap and numeric boundary repair."""

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import psutil

from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.optimization import paired_company_bootstrap, result_row, summarize
from ragrag.settings import ROOT

CONFIGURATIONS = {
    "c400_o60": {"chunk_chars": 400, "overlap": 60},
    "c600_o90": {"chunk_chars": 600, "overlap": 90},
    "c800_o120": {"chunk_chars": 800, "overlap": 120},
    "c1200_o180": {"chunk_chars": 1200, "overlap": 180},
    "c1600_o240": {"chunk_chars": 1600, "overlap": 240},
    "c800_o0": {"chunk_chars": 800, "overlap": 0},
    "c800_o120_numbers": {"chunk_chars": 800, "overlap": 120, "preserve_numeric_tokens": True},
}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    queries = read_jsonl(ROOT / "data/prepared/cfqa-v4" / f"{args.split}.jsonl")
    manifest = json.loads((ROOT / "data/prepared/cfqa-v4/manifest.json").read_text(encoding="utf-8"))
    source_hashes = {report["report_id"]: report["sha256"] for report in manifest["reports"]}
    configs = {name: CONFIGURATIONS[name] for name in args.configs}
    write_json(output / "commitment.json", {
        "dataset": "cfqa-v4", "split": args.split, "query_hash": fingerprint(queries),
        "configurations": configs, "aliases": args.aliases, "edge_policy": "facts",
        "selection": "Primary metric: company macro Recall@8. Train selects at most two non-control candidates "
                     "for a separate company dev comparison; test remains unopened. Keep all regressions.",
        "boundary": "Only source chunk size, overlap and optional numeric-token repair vary. Page parents, "
                    "model, report-local BM25 fusion and rerank blend remain fixed. Shared disk/provider caches "
                    "are retained. Process RSS includes concurrent configurations, not isolated candidate memory.",
    })
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)

    def evaluate(item):
        name, config = item
        directory = output / name
        directory.mkdir()
        runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, edge_policy="facts", **config)
        rows, rss = [], []
        process = psutil.Process()
        started = time.perf_counter()
        try:
            with (directory / f"{args.split}.jsonl").open("w", encoding="utf-8") as stream:
                for number, query in enumerate(queries, 1):
                    before = time.perf_counter()
                    error, documents = None, []
                    try:
                        documents = runtime.search(query["question"])
                        if runtime.last_trace["status"] != "ok":
                            error = runtime.last_trace["status"]
                        elif runtime.last_trace["source_sha256"] != source_hashes.get(runtime.last_trace["report_id"]):
                            raise ValueError("Retrieval source differs from the frozen dataset")
                    except Exception as exception:
                        error = type(exception).__name__
                    row = {
                        **result_row(query, [doc.meta["page_id"] for doc in documents]),
                        "question": query["question"], "gold_pages": query["gold_pages"],
                        "error": error, "trace": dict(runtime.last_trace),
                        "seconds": time.perf_counter() - before,
                    }
                    rows.append(row)
                    rss.append(process.memory_info().rss)
                    stream.write(json.dumps({**row, "documents": [doc.to_dict() for doc in documents]},
                                            ensure_ascii=False) + "\n")
                    stream.flush()
                    if number % 50 == 0:
                        print(json.dumps({"configuration": name, "completed": number, "total": len(queries)}),
                              flush=True)
            receipt = {**summarize(rows), "errors": sum(bool(row["error"]) for row in rows),
                       "seconds": time.perf_counter() - started, "shared_process_peak_rss": max(rss),
                       "retrieval_p50_seconds": float(np.median([row["seconds"] for row in rows])),
                       "retrieval_p95_seconds": float(np.percentile([row["seconds"] for row in rows], 95))}
            write_json(directory / "summary.json", receipt)
            return name, rows, receipt
        finally:
            runtime.close()

    results, summaries = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for future in as_completed([executor.submit(evaluate, item) for item in configs.items()]):
            name, rows, summary = future.result()
            results[name], summaries[name] = rows, summary
            print(json.dumps({"configuration": name, "macro_recall@8": summary["macro_recall@8"],
                              "recall@8": summary["recall@8"], "errors": summary["errors"]}), flush=True)
    comparisons = {
        name: paired_company_bootstrap(results["c800_o120"], rows)
        for name, rows in results.items() if name != "c800_o120"
    } if "c800_o120" in results else {}
    write_json(output / "summary.json", {"configurations": summaries, "comparisons_to_c800_o120": comparisons})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGURATIONS), default=list(CONFIGURATIONS))
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args())
