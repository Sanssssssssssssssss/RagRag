"""Measure uncached natural requests through the selected retrieval and answer path."""

import argparse
import json
import time

from ragrag.artifacts import read_jsonl, write_json
from ragrag.benchmark import ExperimentRuntime
from ragrag.generation import AnswerGenerator
from ragrag.settings import ROOT


def run(name, limit, candidate_name=None):
    root = ROOT / "runs" / name
    suffix = f"-{candidate_name}" if candidate_name else ""
    output = root / f"online-smoke{suffix}.json"
    if output.exists():
        raise ValueError("Preserve the existing online measurement")
    config = json.loads((root / "commitment.json").read_text(encoding="utf-8"))["config"]
    selected = json.loads((root / "selection.json").read_text(encoding="utf-8"))["candidate"]
    if candidate_name:
        selected = next(candidate for candidate in config["candidates"] if candidate["name"] == candidate_name)
    started = time.perf_counter()
    runtime = ExperimentRuntime(config)
    system = runtime.system(selected)
    generator = AnswerGenerator(config["generation_max_tokens"])
    startup_ms = (time.perf_counter() - started) * 1000
    measurements = []
    try:
        queries = read_jsonl(runtime.data_root / "test.jsonl")[:limit]
        for row in queries:
            question = "请根据公开年报核对并给出证据：" + row["question"]
            started = time.perf_counter()
            documents = system.search(question)
            retrieval_ms = (time.perf_counter() - started) * 1000
            answer = generator.answer(question, documents,
                                      pages={page["page_id"]: page for page in runtime.pages},
                                      top_k=config["context_top_k"], expand_pages=True)
            item = {"id": row["id"], "question": question, "retrieval_ms": retrieval_ms,
                    "end_to_end_ms": (time.perf_counter() - started) * 1000,
                    "trace": getattr(system, "last_trace", {}), **answer}
            measurements.append(item)
            write_json(output, {"candidate": selected["name"], "startup_ms": startup_ms, "samples": measurements,
                                "boundary": "Natural paraphrases not used in tuning; no explicit prefetch for these exact requests. Existing caches remain enabled; generated subqueries can hit them. Startup reported separately."})
            print(json.dumps({key: item[key] for key in ("id", "retrieval_ms", "end_to_end_ms", "abstain")}),
                  flush=True)
    finally:
        generator.close()
        system.close()
        runtime.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--candidate")
    args = parser.parse_args()
    run(args.name, args.samples, args.candidate)
