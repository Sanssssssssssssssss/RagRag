"""Paired generation on frozen retrieved pages; no retrieval APIs or test labels."""

import argparse
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.evidence import assemble_evidence
from ragrag.generation import SYSTEM_PROMPT, AnswerGenerator
from ragrag.metrics import answer_metrics
from ragrag.settings import ROOT, provider_settings
from ragrag.table_context import annotate_table_context


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    data = ROOT / "data/prepared" / args.dataset
    queries = read_jsonl(data / f"{args.split}.jsonl")
    retrieval = {r["id"]: r for r in read_jsonl(ROOT / args.retrieval)}
    raw = {p["page_id"]: p for p in read_jsonl(data / "pages.jsonl")}
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    settings = provider_settings()
    prepared = []
    for query in queries:
        row = retrieval[query["id"]]
        if row["question"] != query["question"]:
            raise ValueError("Query text differs from frozen retrieval")
        original = [Document.from_dict(doc) for doc in row["documents"][:8]]
        enriched, receipt = assemble_evidence(original, raw, annotated)
        original_hash = fingerprint([(doc.meta["page_id"], doc.content[:10000]) for doc in original])
        prepared.append((query, original, enriched, receipt, original_hash))
    write_json(output / "commitment.json", {
        "dataset": args.dataset, "split": args.split, "queries_hash": fingerprint(queries),
        "retrieval_hash": fingerprint(list(retrieval.values())), "model": settings["LLM_MODEL"],
        "generation_prompt_hash": fingerprint(SYSTEM_PROMPT), "max_tokens": 4096,
        "length_retry": "One same-input retry at 8192 only on output length exhaustion.",
        "arms": ["baseline", "table_sources"], "queries": len(queries),
        "changed_contexts": sum(before != receipt["context_hash"] for _, _, _, receipt, before in prepared),
        "boundary": "Fixed retrieved primary pages. Auxiliary header/unit sources may add citation pages. "
                    "No retrieval accuracy claim. Identical contexts share one generated output.",
    })
    write_jsonl(output / "context-plan.jsonl", [
        {"id": query["id"], "baseline_context_hash": before, **receipt}
        for query, _, _, receipt, before in prepared
    ])
    with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted((ROOT / "src").rglob("*.py")):
            archive.write(path, path.relative_to(ROOT))
        archive.write(__file__, "scripts/compare_context.py")
    if args.prepare_only:
        return
    answers = {"baseline": [], "table_sources": []}

    def generate(item):
        query, original, enriched, receipt, before = item
        arms = [("baseline", original), ("table_sources", enriched)]
        if int(fingerprint(query["id"])[0], 16) % 2:
            arms.reverse()
        result = {}
        generator = AnswerGenerator(4096)
        try:
            for arm, documents in arms:
                if result and before == receipt["context_hash"]:
                    result[arm] = {**next(iter(result.values())), "shared_identical_context": True}
                    continue
                try:
                    answer = generator.answer(query["question"], documents, top_k=len(documents),
                                              capture_evidence=True)
                    result[arm] = {**answer, "metrics": answer_metrics(
                        answer["answer"], query["answer"], answer["citations"], query["gold_pages"])}
                except Exception as error:
                    result[arm] = {"error": type(error).__name__}
        finally:
            generator.close()
        return {
            arm: {"id": query["id"], "question": query["question"], "reference_answer": query["answer"],
                  "gold_pages": query["gold_pages"], "stock_code": query["stock_code"],
                  "context_changed": before != receipt["context_hash"],
                  "context_assembly": receipt if arm == "table_sources" else None, **value}
            for arm, value in result.items()
        }

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(generate, item) for item in prepared]
        for i, future in enumerate(as_completed(futures), 1):
            for arm, answer in future.result().items():
                answers[arm].append(answer)
                write_jsonl(output / arm / "answers.jsonl", sorted(answers[arm], key=lambda r: r["id"]))
            if i % 10 == 0 or i == len(prepared):
                print(json.dumps({"completed_pairs": i, "total": len(prepared)}), flush=True)
    write_json(output / "generation-summary.json", {
        "seconds": time.perf_counter() - started,
        "arms": {arm: {"answers": len(rows), "errors": sum(bool(r.get("error")) for r in rows),
                       "shared_identical_context": sum(bool(r.get("shared_identical_context")) for r in rows)}
                 for arm, rows in answers.items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cfqa-v3")
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--retrieval", default="runs/round04/rewrite_blend70/train.jsonl")
    parser.add_argument("--output", default="runs/longrun-20261021/context-train-v1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
