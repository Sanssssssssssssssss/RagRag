"""Frozen parameter sweeps, validation veto, and a once-selected holdout comparison."""

import json
import logging
import subprocess
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.cleaning import build_chunks
from ragrag.embedding import EmbeddingService
from ragrag.generation import AnswerGenerator
from ragrag.metrics import aggregate_retrieval, answer_metrics, ranked_unique_pages, retrieval_metrics
from ragrag.retrieval import RetrievalSystem
from ragrag.settings import ROOT, provider_settings


def code_fingerprint():
    return fingerprint({str(path.relative_to(ROOT)): path.read_text(encoding="utf-8")
                        for path in sorted((ROOT / "src").rglob("*.py"))})


def run_retrieval(system, queries):
    results = []
    for query in queries:
        started = time.perf_counter()
        documents = system.search(query["question"])
        elapsed = (time.perf_counter() - started) * 1000
        pages = ranked_unique_pages(documents)
        results.append({
            "id": query["id"], "question": query["question"],
            "retrieved_pages": pages, "gold_pages": query["gold_pages"],
            "retrieval_ms": elapsed, "metrics": retrieval_metrics(pages, query["gold_pages"]),
            "documents": [doc.to_dict() for doc in documents],
        })
    return results


def sweep(run_name: str, config_path: Path):
    output = ROOT / "runs" / run_name
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    data_root = ROOT / "data/prepared/cfqa-v1"
    pages = read_jsonl(data_root / "pages.jsonl")
    train = read_jsonl(data_root / "train.jsonl")
    data_manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    settings = provider_settings()
    commitment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "code_hash": code_fingerprint(),
        "haystack_sha": subprocess.check_output(
            ["git", "-C", str(ROOT / "vendor/haystack"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "config": config, "dataset_hash": data_manifest["corpus_hash"],
        "split_hashes": data_manifest["split_hashes"],
        "models": {"generation": settings["LLM_MODEL"], "embedding": settings["EMBEDDING_MODEL"]},
        "selection_rule": "Rank train Recall@10, then NDCG@10, then lower retrieval P95. Dev veto if Recall@10 is below baseline. Evaluate holdout only after selection.",
        "metric_unit": "Ranked unique PDF pages, deduplicated from at most retrieval_top_k chunks.",
        "latency_scope": "Retrieval including cached query embedding lookup; remote query embedding is prefetched and logged separately. Qdrant local mode, single sequential request stream.",
    }
    write_json(output / "commitment.json", commitment)
    with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in (ROOT / "src").rglob("*.py"):
            archive.write(path, path.relative_to(ROOT))
    embeddings = EmbeddingService(config["embedding_dimensions"], config["embedding_batch_size"],
                                  config["embedding_workers"])
    embeddings.embed([query["question"] for query in train])
    summaries, corpus_cache = [], {}
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    for candidate in config["candidates"]:
        started = time.perf_counter()
        key = (candidate["clean"], candidate["chunk_chars"], candidate["overlap"])
        if key not in corpus_cache:
            corpus_cache[key] = build_chunks(pages, candidate)
        documents, audit = corpus_cache[key]
        system = RetrievalSystem(documents, candidate, config, embeddings)
        index_seconds = time.perf_counter() - started
        try:
            results = run_retrieval(system, train)
        finally:
            system.close()
        summary = {"name": candidate["name"], **aggregate_retrieval(results),
                   "index_or_load_seconds": index_seconds, "cleaning": audit}
        summaries.append(summary)
        write_jsonl(output / candidate["name"] / "train.jsonl", results)
        write_json(output / candidate["name"] / "summary.json", summary)
        write_json(output / "train-summary.json", summaries)
        print(json.dumps({k: summary[k] for k in
                          ("name", "recall@10", "ndcg@10", "retrieval_p95_ms")}), flush=True)
    ranked = sorted(summaries, key=lambda row: (-row["recall@10"], -row["ndcg@10"], row["retrieval_p95_ms"]))
    provisional = next(c for c in config["candidates"] if c["name"] == ranked[0]["name"])
    baseline = config["candidates"][0]
    validation = read_jsonl(data_root / "dev.jsonl")
    embeddings.embed([query["question"] for query in validation])
    validation_summaries = {}
    for candidate in {c["name"]: c for c in (baseline, provisional)}.values():
        key = (candidate["clean"], candidate["chunk_chars"], candidate["overlap"])
        documents, _ = corpus_cache[key]
        system = RetrievalSystem(documents, candidate, config, embeddings)
        try:
            results = run_retrieval(system, validation)
        finally:
            system.close()
        write_jsonl(output / candidate["name"] / "dev.jsonl", results)
        validation_summaries[candidate["name"]] = aggregate_retrieval(results)
    keep = validation_summaries[provisional["name"]]["recall@10"] >= validation_summaries[baseline["name"]]["recall@10"]
    selected = provisional if keep else baseline
    selection = {"candidate": selected, "provisional": provisional["name"], "dev_veto": not keep,
                 "baseline": baseline, "dev": validation_summaries, "commitment_hash": fingerprint(commitment)}
    write_json(output / "selection.json", selection)
    embeddings.close()
    return selection


def evaluate_holdout(run_name: str, answer_limit=0):
    output = ROOT / "runs" / run_name
    if (output / "holdout-summary.json").exists():
        raise ValueError("Holdout already evaluated for this frozen run; see existing receipts")
    commitment = json.loads((output / "commitment.json").read_text(encoding="utf-8"))
    if code_fingerprint() != commitment["code_hash"]:
        raise ValueError("Code changed after the sweep; create a new frozen run")
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    config = commitment["config"]
    data_root = ROOT / "data/prepared/cfqa-v1"
    pages = read_jsonl(data_root / "pages.jsonl")
    queries = read_jsonl(data_root / "test.jsonl")
    if fingerprint(queries) != commitment["split_hashes"]["test"]:
        raise ValueError("Holdout dataset changed")
    embeddings = EmbeddingService(config["embedding_dimensions"], config["embedding_batch_size"],
                                  config["embedding_workers"])
    embeddings.embed([query["question"] for query in queries])
    summaries = {}
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    for candidate in {c["name"]: c for c in (selection["baseline"], selection["candidate"])}.values():
        documents, _ = build_chunks(pages, candidate)
        system = RetrievalSystem(documents, candidate, config, embeddings)
        try:
            results = run_retrieval(system, queries)
            if answer_limit:
                generate_comparison(system, queries[:answer_limit], pages, config,
                                    output / candidate["name"] / "answers.jsonl")
        finally:
            system.close()
        write_jsonl(output / candidate["name"] / "test.jsonl", results)
        summaries[candidate["name"]] = aggregate_retrieval(results)
    write_json(output / "holdout-summary.json", summaries)
    embeddings.close()
    return summaries


def generate_comparison(system, queries, pages, config, output_path):
    page_map = {page["page_id"]: page for page in pages}
    prepared = [(query, system.search(query["question"])) for query in queries]

    def generate(pair):
        query, documents = pair
        generator = AnswerGenerator(config["generation_max_tokens"])
        try:
            result = generator.answer(query["question"], documents, pages=page_map,
                                      top_k=config["context_top_k"], expand_pages=True, capture_evidence=True)
        finally:
            generator.close()
        return {"id": query["id"], "question": query["question"], "reference_answer": query["answer"],
                "gold_pages": query["gold_pages"], **result,
                "metrics": answer_metrics(result["answer"], query["answer"], result["citations"],
                                          query["gold_pages"])}

    results = []
    with ThreadPoolExecutor(max_workers=config["generation_workers"]) as pool:
        futures = {pool.submit(generate, pair): pair[0] for pair in prepared}
        for future in as_completed(futures):
            query = futures[future]
            try:
                results.append(future.result())
            except Exception as error:
                results.append({"id": query["id"], "error": type(error).__name__})
            write_jsonl(output_path, sorted(results, key=lambda row: row["id"]))
    return results
