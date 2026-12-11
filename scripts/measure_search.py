"""Measure the frozen search winner and control without selecting on test results."""

import argparse
import json
import time

from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.benchmark import ExperimentRuntime
from ragrag.experiment import generate_comparison
from ragrag.optimization import BASELINE
from ragrag.retrieval import ChineseBM25Retriever
from ragrag.settings import ROOT
from ragrag.structure import parent_page_map, structured_chunks


def inputs(root):
    commitment = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    return commitment["config"], selection["finalists"]


def answers(root):
    config, candidates = inputs(root)
    data = ROOT / "data/prepared" / config["dataset"]
    queries, pages = read_jsonl(data / "test.jsonl"), read_jsonl(data / "pages.jsonl")
    for candidate in candidates:
        output = root / candidate["name"] / "answers.jsonl"
        if output.exists():
            raise ValueError(f"Answers already exist: {candidate['name']}")
        rows = read_jsonl(output.with_name("test.jsonl"))
        retrieval = {row["question"]: row for row in rows}

        class FrozenRetrieval:
            def search(self, question):
                return [Document.from_dict(doc) for doc in retrieval[question]["documents"]]

        generate_comparison(FrozenRetrieval(), queries, pages, config, output)
        print(json.dumps({"answers_completed": candidate["name"], "questions": len(queries)}), flush=True)


def indexes(root):
    config, _ = inputs(root)
    output = root / "index-cache-measurement.json"
    if output.exists():
        raise ValueError("Cache benchmark already exists")
    pages = read_jsonl(ROOT / "data/prepared" / config["dataset"] / "pages.jsonl")
    chunks, annotated, _ = structured_chunks(pages)
    groups = {"structured": chunks, "pages": list(parent_page_map(annotated).values())}
    cache = ROOT / ".cache" / f"bm25-measurement-{root.name}"
    cache.mkdir(exist_ok=False)
    receipts = {}
    for name, docs in groups.items():
        start = time.perf_counter()
        built = ChineseBM25Retriever(docs, k1=1.2, b=.35, top_k=80, cache_dir=cache)
        build_s = time.perf_counter() - start
        start = time.perf_counter()
        loaded = ChineseBM25Retriever(docs, k1=1.2, b=.35, top_k=80, cache_dir=cache)
        load_s = time.perf_counter() - start
        probes = ["营业收入 同比增长", "母公司 期末 长期股权投资", "产品 主营业务 毛利率"]
        comparisons = []
        for query in probes:
            for report in ("", docs[0].meta["report_id"]):
                a = [(d.id, d.score) for d in built.run(query, report_id=report)["documents"]]
                b = [(d.id, d.score) for d in loaded.run(query, report_id=report)["documents"]]
                comparisons.append(a == b)
        assert not built.cache_hit and loaded.cache_hit and all(comparisons)
        receipts[name] = {"documents": len(docs), "build_seconds": build_s, "load_seconds": load_s,
                          "identical_rank_and_scores": all(comparisons), "comparisons": len(comparisons)}
    write_json(output, receipts)
    print(json.dumps(receipts), flush=True)


def online(root):
    config, candidates = inputs(root)
    candidates = [c for c in candidates if c["name"] == BASELINE["name"] or not c["rewrite"]]
    output = root / "online-retrieval.json"
    if output.exists():
        raise ValueError("Online benchmark already exists")
    start = time.perf_counter()
    runtime = ExperimentRuntime(config)
    systems = {candidate["name"]: runtime.system(candidate) for candidate in candidates}
    startup = time.perf_counter() - start
    queries = read_jsonl(runtime.data_root / "test.jsonl")[:8]
    rows = []
    try:
        for repeat in range(2):
            for index, query in enumerate(queries):
                question = "请核对公开年报原文并定位相关证据，注意报表口径：" + query["question"]
                ordered = candidates if index % 2 == 0 else list(reversed(candidates))
                for candidate in ordered:
                    name = candidate["name"]
                    before = len(read_jsonl(ROOT / "runs/api-usage.jsonl"))
                    start = time.perf_counter()
                    docs = systems[name].search(question)
                    elapsed = time.perf_counter() - start
                    calls = read_jsonl(ROOT / "runs/api-usage.jsonl")[before:]
                    rows.append({
                        "candidate": name, "id": query["id"], "repeat": repeat, "seconds": elapsed,
                        "pages": [doc.id for doc in docs[:8]], "trace": systems[name].last_trace,
                        "new_call_kinds": [row["kind"] for row in calls],
                    })
                    write_json(output, {
                        "shared_runtime_startup_seconds": startup, "samples": rows,
                        "boundary": "8 questions, two passes, alternating candidate order. New fixed paraphrase, no prefetch; existing caches enabled and all actual API misses recorded. Shared startup includes both systems. Retrieval only.",
                        "candidate_hashes": {c["name"]: fingerprint(c) for c in candidates},
                    })
                    print(json.dumps({k: rows[-1][k] for k in ("candidate", "id", "repeat", "seconds")}),
                          flush=True)
    finally:
        for system in systems.values():
            system.close()
        runtime.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["answers", "indexes", "online"])
    parser.add_argument("--name", default="round05")
    args = parser.parse_args()
    {"answers": answers, "indexes": indexes, "online": online}[args.phase](ROOT / "runs" / args.name)
