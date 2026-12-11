"""Controlled lexical-branch diagnosis while new remote embeddings are unavailable."""

import argparse
import json
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from ragrag.advanced import MultiStageRetriever, fuse_candidates
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.cleaning import build_chunks
from ragrag.metrics import retrieval_metrics
from ragrag.optimization import BASELINE, summarize
from ragrag.planning import QueryPlanner
from ragrag.settings import ROOT
from ragrag.structure import structured_chunks


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "data/prepared" / args.dataset
    pages = read_jsonl(data / "pages.jsonl")
    queries = read_jsonl(data / f"{args.split}.jsonl")
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    config = {"embedding_dimensions": 1024, "retrieval_top_k": 80}
    candidate = {**BASELINE, "child_method": "bm25", "rerank": False, "rewrite": True}
    write_json(output / "commitment.json", {
        "dataset": args.dataset, "split": args.split, "query_hash": fingerprint(queries),
        "corpus_hash": fingerprint(pages), "candidate": candidate,
        "variants": ["legacy_original", "legacy_rewrite", "strict_original", "strict_rewrite"],
        "boundary": "Diagnostic lexical replacement for unavailable new embeddings, not the retained dense "
                    "baseline. Only table metadata policy differs within each matched pair.",
    })
    with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "src").rglob("*.py")):
            archive.write(path, path.relative_to(ROOT))
        archive.write(__file__, "scripts/benchmark_lexical_cleaning.py")
    planner = QueryPlanner()
    plans = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(planner.plan, query["question"]): query for query in queries}
        for number, future in enumerate(as_completed(futures), 1):
            query = futures[future]
            try:
                plans[query["question"]] = future.result()
            except Exception as error:
                plans[query["question"]] = {"error": type(error).__name__, "queries": []}
            if number % 50 == 0:
                print(json.dumps({"planned": number, "total": len(queries)}), flush=True)
    planner.close()
    write_json(output / "plans.json", plans)

    class FrozenPlanner:
        def plan(self, question):
            return plans[question]

    clean, clean_audit = build_chunks(pages, {"clean": True, "chunk_chars": 800, "overlap": 120})
    write_json(output / "clean-audit.json", clean_audit)
    summaries, timings = {}, {}
    for policy in ("legacy", "strict"):
        started = time.perf_counter()
        structured, annotated, audit = structured_chunks(pages, context_policy=policy)
        system = MultiStageRetriever(structured, annotated, candidate, config, None,
                                     dense_documents=clean, planner=FrozenPlanner())
        timings[policy] = {"index_or_load_seconds": time.perf_counter() - started, "structure": audit}
        results = {"original": [], "rewrite": []}
        features = []
        try:
            for number, query in enumerate(queries, 1):
                branches = system.recall_branches(query["question"])
                features.append({"id": query["id"], "trace": system.last_trace,
                                 "branches": [[[doc.id for doc in docs] for docs in variant]
                                              for variant in branches]})
                for variant in results:
                    documents = fuse_candidates(branches, system.parents, {
                        **candidate, "rewrite": variant == "rewrite"})
                    ranked = [doc.meta["page_id"] for doc in documents]
                    plan_error = plans[query["question"]].get("error") if variant == "rewrite" else None
                    results[variant].append({
                        "id": query["id"], "question": query["question"], "stock_code": query["stock_code"],
                        "gold_pages": query["gold_pages"], "retrieved_pages": ranked,
                        "metrics": retrieval_metrics([] if plan_error else ranked, query["gold_pages"]),
                        "documents": [doc.to_dict() for doc in documents],
                        "query_plan_error": plan_error,
                    })
                if number % 50 == 0:
                    print(json.dumps({"policy": policy, "retrieved": number, "total": len(queries)}), flush=True)
        finally:
            system.close()
        for variant, rows in results.items():
            name = f"{policy}_{variant}"
            write_jsonl(output / name / f"{args.split}.jsonl", rows)
            summaries[name] = summarize(rows)
        write_jsonl(output / f"{policy}-features.jsonl", features)
        write_json(output / "summary.json", summaries)
        write_json(output / "index-timing.json", timings)
        print(json.dumps({"policy": policy, **{
            name: {key: value for key, value in summary.items() if key != "per_company"}
            for name, summary in summaries.items() if name.startswith(policy)
        }}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cfqa-v4")
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--output", default="runs/longrun-20261021/lexical-train-v1")
    run(parser.parse_args())
