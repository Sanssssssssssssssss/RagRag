"""Evaluate frozen training selections on new-company development questions."""

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from ragrag.advanced import MultiStageRetriever, fuse_candidates
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.cleaning import build_chunks
from ragrag.optimization import BASELINE, paired_company_bootstrap, result_row, summarize
from ragrag.reranking import CachedReranker, blend_ranks
from ragrag.settings import ROOT
from ragrag.structure import structured_chunks


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    selected = json.loads((ROOT / args.selection).read_text(encoding="utf-8"))
    candidates = [{**trial["candidate"], "child_method": "bm25"} for trial in selected["selected"]]
    candidates.insert(0, {**BASELINE, "name": "legacy_original_control", "policy": "legacy",
                          "child_method": "bm25", "rewrite": False, "rerank": False})
    if any(candidate["rewrite"] for candidate in candidates):
        raise ValueError("This frozen no-rewrite validation does not support rewritten selections")
    data = ROOT / "data/prepared/cfqa-v4"
    queries, pages = read_jsonl(data / "dev.jsonl"), read_jsonl(data / "pages.jsonl")
    write_json(output / "commitment.json", {
        "selection_hash": fingerprint(selected), "candidates": candidates,
        "query_hash": fingerprint(queries), "corpus_hash": fingerprint(pages),
        "boundary": "New-company dev evaluation of train-frozen lexical selections; no embeddings or test labels.",
    })
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    clean, _ = build_chunks(pages, {"clean": True, "chunk_chars": 800, "overlap": 120})
    reranker = CachedReranker(workers=4)
    all_results, summaries = {}, {}
    try:
        for policy in ("legacy", "strict"):
            structured, annotated, _ = structured_chunks(pages, context_policy=policy)
            system = MultiStageRetriever(
                structured, annotated, {**BASELINE, "child_method": "bm25", "rewrite": False, "rerank": False},
                {"retrieval_top_k": 80, "embedding_dimensions": 1024}, None, dense_documents=clean)
            matching = [candidate for candidate in candidates if candidate["policy"] == policy]
            prepared = []
            try:
                for number, query in enumerate(queries, 1):
                    branches = system.recall_branches(query["question"])
                    for candidate in matching:
                        prepared.append((candidate, query, fuse_candidates(branches, system.parents, candidate)))
                    if number % 50 == 0:
                        print(json.dumps({"policy": policy, "dev_retrieved": number, "total": len(queries)}), flush=True)
            finally:
                system.close()

            def finish(item):
                candidate, query, documents = item
                started = time.perf_counter()
                error = None
                try:
                    if candidate["rerank"]:
                        scores = reranker.scores(query["question"], documents)
                        documents = blend_ranks(documents, scores, candidate["blend"])
                except Exception as exception:
                    error = type(exception).__name__
                    documents = []
                return {
                    **result_row(query, [doc.meta["page_id"] for doc in documents]),
                    "question": query["question"], "gold_pages": query["gold_pages"],
                    "candidate": candidate["name"], "documents": [doc.to_dict() for doc in documents],
                    "error": error, "rerank_seconds": time.perf_counter() - started,
                }

            for candidate in matching:
                all_results[candidate["name"]] = []
            with ThreadPoolExecutor(max_workers=4) as pool:
                jobs = [pool.submit(finish, item) for item in prepared]
                for number, future in enumerate(as_completed(jobs), 1):
                    row = future.result()
                    all_results[row["candidate"]].append(row)
                    write_jsonl(output / row["candidate"] / "dev.jsonl",
                                sorted(all_results[row["candidate"]], key=lambda r: r["id"]))
                    if number % 50 == 0:
                        print(json.dumps({"policy": policy, "dev_scored": number, "total": len(jobs)}), flush=True)
            for candidate in matching:
                name = candidate["name"]
                summaries[name] = {**summarize(all_results[name]),
                                   "errors": sum(bool(row["error"]) for row in all_results[name])}
            write_json(output / "summary.json", summaries)
    finally:
        reranker.close()
    control = all_results["legacy_original_control"]
    write_json(output / "paired-company-bootstrap.json", {
        name: paired_company_bootstrap(control, rows) for name, rows in all_results.items()
        if name != "legacy_original_control"})
    print(json.dumps({name: {key: value for key, value in summary.items() if key != "per_company"}
                      for name, summary in summaries.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", default="runs/longrun-20261021/lexical-rerank-train-v1/selection.json")
    parser.add_argument("--output", default="runs/longrun-20261021/lexical-dev-v1")
    run(parser.parse_args())
