"""Ablation selection with fresh companies, shared indexes and held-out answers."""

import json
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from haystack import Document

from ragrag.advanced import MultiStageRetriever, strip_entities
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.cleaning import build_chunks
from ragrag.embedding import EmbeddingService
from ragrag.experiment import code_fingerprint, generate_comparison
from ragrag.metrics import aggregate_retrieval, ranked_unique_pages, retrieval_metrics
from ragrag.planning import QueryPlanner
from ragrag.reranking import CachedReranker
from ragrag.retrieval import RetrievalSystem, open_vector_store, resolve_report_scope
from ragrag.settings import ROOT, provider_settings
from ragrag.structure import structured_chunks


class ExperimentRuntime:
    def __init__(self, config):
        self.config = config
        self.data_root = ROOT / "data/prepared" / config["dataset"]
        self.pages = read_jsonl(self.data_root / "pages.jsonl")
        self.manifest = json.loads((self.data_root / "manifest.json").read_text(encoding="utf-8"))
        logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
        self.clean, _ = build_chunks(self.pages, {"clean": True, "chunk_chars": 800, "overlap": 120})
        self.raw, _ = build_chunks(self.pages, {"clean": False, "chunk_chars": 800, "overlap": 120})
        self.structured, self.annotated, self.structure_audit = structured_chunks(
            self.pages, context_policy=config.get("table_context_policy", "legacy"))
        self.embeddings = EmbeddingService(config["embedding_dimensions"], config["embedding_batch_size"],
                                           config["embedding_workers"],
                                           cache_only=config.get("embedding_cache_only", False))
        self.store = open_vector_store(self.clean, self.embeddings,
                                       fingerprint([doc.id for doc in self.clean]), config["embedding_dimensions"])
        self.reranker = CachedReranker(config["rerank_workers"])
        self.planner = QueryPlanner()
        self.feature_cache = {}
        self.reports = {doc.meta["report_id"]: doc.meta for doc in self.clean}

    def system(self, candidate):
        if candidate["stage"] == "simple":
            return RetrievalSystem(self.clean if candidate["clean"] else self.raw, candidate, self.config,
                                   self.embeddings, shared_store=self.store)
        return MultiStageRetriever(
            self.structured, self.annotated, candidate, self.config, self.embeddings,
            dense_documents=self.clean, reranker=self.reranker, planner=self.planner, shared_store=self.store,
        )

    def prefetch(self, queries, rewrite=False):
        texts = [query["question"] for query in queries]
        for query in queries:
            scope = resolve_report_scope(query["question"], self.reports)
            if scope:
                texts.append(strip_entities(query["question"], self.reports[scope]))
        if rewrite:
            plans = self.planner.prefetch([q["question"] for q in queries], workers=4)
            for plan in plans.values():
                texts.extend(plan["queries"])
        self.embeddings.embed(list(dict.fromkeys(texts)))

    def evaluate(self, candidate, queries):
        key = fingerprint({k: v for k, v in candidate.items() if k not in {"name", "rerank", "blend"}})
        system = self.system(candidate)
        prepared = []
        try:
            for query in queries:
                cached_key = (key, query["id"])
                if cached_key not in self.feature_cache:
                    started = time.perf_counter()
                    if candidate["stage"] == "advanced":
                        documents = system.candidate_search(query["question"])
                        trace = dict(system.last_trace)
                    else:
                        documents = system.search(query["question"])
                        trace = {}
                    self.feature_cache[cached_key] = {
                        "documents": documents, "candidate_ms": (time.perf_counter() - started) * 1000,
                        "trace": trace,
                    }
                prepared.append((query, self.feature_cache[cached_key]))
        finally:
            system.close()

        def score(pair):
            query, feature = pair
            started = time.perf_counter()
            documents = feature["documents"]
            if candidate.get("rerank"):
                documents = self.reranker.run(query["question"], documents,
                                              blend=candidate.get("blend", 0.0))["documents"]
            rerank_ms = (time.perf_counter() - started) * 1000
            ranked = ranked_unique_pages(documents)
            return {
                "id": query["id"], "question": query["question"], "gold_pages": query["gold_pages"],
                "retrieved_pages": ranked, "metrics": retrieval_metrics(ranked, query["gold_pages"]),
                "retrieval_ms": feature["candidate_ms"] + rerank_ms,
                "candidate_ms": feature["candidate_ms"], "rerank_ms": rerank_ms,
                "trace": feature["trace"], "documents": [doc.to_dict() for doc in documents],
            }

        results = []
        with ThreadPoolExecutor(max_workers=self.config["rerank_workers"]) as executor:
            futures = [executor.submit(score, pair) for pair in prepared]
            for future in as_completed(futures):
                results.append(future.result())
                if candidate.get("rerank") and len(results) % 20 == 0:
                    print(json.dumps({"candidate": candidate["name"], "scored": len(results),
                                      "total": len(queries)}), flush=True)
        return sorted(results, key=lambda row: row["id"])

    def close(self):
        self.store.close()
        self.embeddings.close()
        self.reranker.close()
        self.planner.close()


def rank_key(row):
    return (-row["recall@8"], -row["ndcg@10"], -row["mrr"])


def optimize(name, config_path):
    output = ROOT / "runs" / name
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    settings = provider_settings()
    data_root = ROOT / "data/prepared" / config["dataset"]
    manifest = json.loads((data_root / "manifest.json").read_text(encoding="utf-8"))
    commitment = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "config": config,
        "code_hash": code_fingerprint(), "dataset_hash": manifest["corpus_hash"],
        "split_hashes": manifest["split_hashes"],
        "models": {key: settings[key] for key in ("LLM_MODEL", "EMBEDDING_MODEL", "RERANK_MODEL")},
        "selection_rule": "Top three advanced candidates on train Recall@8 then NDCG@10/MRR; compare them and all simple controls on dev with the same ordering. Holdout once after selection.",
        "latency_scope": "Query plans and query embeddings prefetched; rerank API misses measured and cached for ablations. Cold rerank service durations are in the API ledger. Not an end-to-end online latency claim.",
    }
    write_json(output / "commitment.json", commitment)
    with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as snapshot:
        for path in (ROOT / "src").rglob("*.py"):
            snapshot.write(path, path.relative_to(ROOT))
    runtime = ExperimentRuntime(config)
    try:
        train = read_jsonl(data_root / "train.jsonl")
        runtime.prefetch(train, rewrite=True)
        summaries = []
        for candidate in config["candidates"]:
            rows = runtime.evaluate(candidate, train)
            summary = {"name": candidate["name"], "stage": candidate["stage"], **aggregate_retrieval(rows)}
            summaries.append(summary)
            write_jsonl(output / candidate["name"] / "train.jsonl", rows)
            write_json(output / "train-summary.json", summaries)
            print(json.dumps({k: summary[k] for k in ("name", "recall@8", "recall@10", "ndcg@10")}), flush=True)
        finalists = sorted([row for row in summaries if row["stage"] == "advanced"], key=rank_key)[:3]
        selected_names = {row["name"] for row in finalists}
        selected_names.update(c["name"] for c in config["candidates"] if c["stage"] == "simple")
        dev = read_jsonl(data_root / "dev.jsonl")
        runtime.prefetch(dev, rewrite=any(
            c.get("rewrite") and c["name"] in selected_names for c in config["candidates"]
        ))
        validation = []
        for candidate in config["candidates"]:
            if candidate["name"] not in selected_names:
                continue
            rows = runtime.evaluate(candidate, dev)
            summary = {"name": candidate["name"], "stage": candidate["stage"], **aggregate_retrieval(rows)}
            validation.append(summary)
            write_jsonl(output / candidate["name"] / "dev.jsonl", rows)
            write_json(output / "dev-summary.json", validation)
            print(json.dumps({"dev": summary["name"], "recall@8": summary["recall@8"],
                              "ndcg@10": summary["ndcg@10"]}), flush=True)
        winner = sorted(validation, key=rank_key)[0]
        best_simple = sorted([row for row in validation if row["stage"] == "simple"], key=rank_key)[0]
        selection = {
            "candidate": next(c for c in config["candidates"] if c["name"] == winner["name"]),
            "best_simple": next(c for c in config["candidates"] if c["name"] == best_simple["name"]),
            "finalists": sorted(selected_names), "dev": validation, "commitment_hash": fingerprint(commitment),
        }
        write_json(output / "selection.json", selection)
        return selection
    finally:
        runtime.close()


def holdout(name, answers=0):
    output = ROOT / "runs" / name
    if (output / "holdout-summary.json").exists() or (output / "holdout-started.json").exists():
        raise ValueError("Holdout already started; preserve it and inspect its receipts")
    commitment = json.loads((output / "commitment.json").read_text(encoding="utf-8"))
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    if commitment["code_hash"] != code_fingerprint() or selection["commitment_hash"] != fingerprint(commitment):
        raise ValueError("Frozen code or selection commitment changed")
    settings = provider_settings()
    if any(settings[key] != model for key, model in commitment["models"].items()):
        raise ValueError("Models differ from the frozen configuration")
    config = commitment["config"]
    root = ROOT / "data/prepared" / config["dataset"]
    queries = read_jsonl(root / "test.jsonl")
    if fingerprint(queries) != commitment["split_hashes"]["test"]:
        raise ValueError("Holdout dataset changed")
    if fingerprint(read_jsonl(root / "pages.jsonl")) != commitment["dataset_hash"]:
        raise ValueError("Corpus changed")
    write_json(output / "holdout-started.json", {"utc": datetime.now(timezone.utc).isoformat(),
                                               "questions": len(queries), "answers_per_config": answers})
    runtime = ExperimentRuntime(config)
    try:
        candidates = [c for c in config["candidates"] if c["stage"] == "simple"]
        if selection["candidate"]["name"] not in {c["name"] for c in candidates}:
            candidates.append(selection["candidate"])
        runtime.prefetch(queries, rewrite=selection["candidate"].get("rewrite", False))
        summaries = {}
        for candidate in candidates:
            rows = runtime.evaluate(candidate, queries)
            summaries[candidate["name"]] = aggregate_retrieval(rows)
            write_jsonl(output / candidate["name"] / "test.jsonl", rows)
            write_json(output / "holdout-retrieval-progress.json", summaries)
        # Use frozen retrieved evidence for the answer comparison; do not reretrieve or change ordering.
        answer_names = {"old_hybrid", selection["best_simple"]["name"], selection["candidate"]["name"]}
        if answers:
            for candidate in candidates:
                if candidate["name"] not in answer_names:
                    continue
                retrieval = {row["question"]: row for row in read_jsonl(output / candidate["name"] / "test.jsonl")}

                class FrozenRetrieval:
                    def search(self, question):
                        return [Document.from_dict(row) for row in retrieval[question]["documents"]]

                generate_comparison(FrozenRetrieval(), queries[:answers], runtime.pages, config,
                                    output / candidate["name"] / "answers.jsonl")
        write_json(output / "holdout-summary.json", summaries)
        return summaries
    finally:
        runtime.close()
