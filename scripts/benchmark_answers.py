"""Natural-question answers from frozen retrieval, with a labelled oracle diagnostic."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack

import numpy as np
from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.evidence import assemble_evidence
from ragrag.generation import PROMPT_PROFILES, AnswerGenerator
from ragrag.metrics import answer_metrics
from ragrag.settings import ROOT, provider_settings
from ragrag.table_context import annotate_table_context

ARMS = ("control", "reranked", "reranked_sources", "oracle_sources")


def prepare(args):
    data = ROOT / "data/prepared" / args.dataset
    queries = read_jsonl(data / f"{args.split}.jsonl")
    raw = {p["page_id"]: p for p in read_jsonl(data / "pages.jsonl")}
    annotated = {p["page_id"]: p for p in annotate_table_context(list(raw.values()))[0]}
    retrieval = {}
    hashes = {}
    for name, relative in (("control", args.control), ("reranked", args.reranked)):
        rows = read_jsonl(ROOT / relative)
        hashes[name] = {"path": relative, "hash": fingerprint(rows)}
        retrieval[name] = {row["id"]: row for row in rows}
        if len(retrieval[name]) != len(rows):
            raise ValueError("Duplicate frozen retrieval IDs")
    prepared = []
    for query in queries:
        contexts, receipts = {}, {}
        for name in ("control", "reranked"):
            row = retrieval[name][query["id"]]
            if row["question"] != query["question"] or row.get("error"):
                raise ValueError("Retrieval is incomplete or refers to another question")
            contexts[name] = [Document.from_dict(doc) for doc in row["documents"][:args.top_k]]
        if "reranked_sources" in args.arms:
            contexts["reranked_sources"], receipts["reranked_sources"] = assemble_evidence(
                contexts["reranked"], raw, annotated, top_k=args.top_k)
        if "oracle_sources" in args.arms:
            oracle = [
                Document(id=pid, content="\n".join(row["text"] for row in raw[pid]["rows"]),
                         meta={"page_id": pid, "report_id": raw[pid]["report_id"]})
                for pid in query["gold_pages"]
            ]
            contexts["oracle_sources"], receipts["oracle_sources"] = assemble_evidence(
                oracle, raw, annotated, top_k=len(oracle))
        context_hashes = {
            arm: fingerprint([(doc.meta["page_id"], doc.content[:10000]) for doc in docs])
            for arm, docs in contexts.items()
        }
        prepared.append((query, contexts, context_hashes, receipts))
    return queries, prepared, hashes


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    queries, prepared, retrieval_hashes = prepare(args)
    settings = provider_settings()
    write_json(output / "commitment.json", {
        "dataset": args.dataset, "split": args.split, "queries": len(queries),
        "queries_hash": fingerprint(queries), "retrieval": retrieval_hashes,
        "model": settings["LLM_MODEL"], "prompt_hash": fingerprint(PROMPT_PROFILES[args.prompt_profile]),
        "prompt_profile": args.prompt_profile, "top_k": args.top_k,
        "max_tokens": 4096, "length_retry": 8192, "arms": args.arms,
        "boundary": "Natural questions, fixed retrieved pages and model. Identical contexts share one output. "
                    "oracle_sources uses labelled relevant pages and is a diagnostic, not an upper bound or deployable retrieval. "
                    "Reference labels never enter answer prompts. Character F1 and citation overlap are not factual accuracy.",
    })
    write_jsonl(output / "context-plan.jsonl", [
        {"id": query["id"], "context_hashes": hashes, "assemblies": receipts}
        for query, _, hashes, receipts in prepared
    ])
    if args.prepare_only:
        return

    def generate(item):
        query, contexts, hashes, receipts = item
        order = list(args.arms)
        offset = int(fingerprint(query["id"])[0], 16) % len(order)
        order = order[offset:] + order[:offset]
        shared, answers = {}, {}
        generator = AnswerGenerator(4096, prompt_profile=args.prompt_profile)
        try:
            for arm in order:
                key = hashes[arm]
                reused = key in shared
                if not reused:
                    try:
                        shared[key] = generator.answer(
                            query["question"], contexts[arm], top_k=len(contexts[arm]), capture_evidence=True)
                    except Exception as error:
                        shared[key] = {"error": type(error).__name__}
                value = shared[key]
                answers[arm] = {
                    "id": query["id"], "stock_code": query["stock_code"], "question": query["question"],
                    "reference_answer": query["answer"], "gold_pages": query["gold_pages"],
                    "arm": arm, "context_hash": key, "context_assembly": receipts.get(arm),
                    "shared_identical_context": reused, **value,
                }
                if not value.get("error"):
                    answers[arm]["metrics"] = answer_metrics(
                        value["answer"], query["answer"], value["citations"], query["gold_pages"])
        finally:
            generator.close()
        return answers

    started = time.perf_counter()
    records = {arm: [] for arm in args.arms}
    with ExitStack() as stack:
        streams = {}
        for arm in args.arms:
            (output / arm).mkdir()
            streams[arm] = stack.enter_context((output / arm / "answers.jsonl").open("w", encoding="utf-8"))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(generate, item) for item in prepared]
            for number, future in enumerate(as_completed(jobs), 1):
                for arm, row in future.result().items():
                    streams[arm].write(json.dumps(row, ensure_ascii=False) + "\n")
                    streams[arm].flush()
                    records[arm].append(row)
                if number % 10 == 0 or number == len(prepared):
                    print(json.dumps({"completed_questions": number, "total": len(prepared)}), flush=True)
    summaries = {}
    for arm, rows in records.items():
        successful = [row for row in rows if not row.get("error")]
        times = [row["generation_ms"] for row in successful]
        summaries[arm] = {
            "answers": len(rows), "errors": len(rows) - len(successful),
            "abstentions": sum(row.get("abstain", False) for row in successful),
            "parse_errors": sum(row.get("parse_error", False) for row in successful),
            "invalid_citation_answers": sum(bool(row.get("invalid_citations")) for row in successful),
            "truncated_context_answers": sum(bool(row.get("truncated_context_pages")) for row in successful),
            "shared_identical_context": sum(row["shared_identical_context"] for row in rows),
            "generation_p50_ms": float(np.median(times)) if times else None,
            "generation_p95_ms": float(np.percentile(times, 95)) if times else None,
            "context_characters_mean": float(np.mean([row["context_characters"] for row in successful])),
            "metrics_errors_zero": {
                metric: sum(row["metrics"][metric] for row in successful) / len(rows)
                for metric in ("character_f1", "citation_page_precision", "citation_page_recall")
            },
        }
    summary = {"seconds": time.perf_counter() - started, "arms": summaries,
               "distinct_generation_requests": sum(not row["shared_identical_context"]
                                                   for rows in records.values() for row in rows)}
    write_json(output / "generation-summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="cfqa-v4")
    parser.add_argument("--split", choices=["train", "dev", "test"], default="train")
    parser.add_argument("--control", required=True)
    parser.add_argument("--reranked", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=list(ARMS))
    parser.add_argument("--prompt-profile", choices=list(PROMPT_PROFILES), default="baseline")
    parser.add_argument("--prepare-only", action="store_true")
    options = parser.parse_args()
    if not 1 <= options.top_k <= 24 or len(set(options.arms)) != len(options.arms):
        parser.error("Choose a page budget from 1 to 24 and distinct answer arms")
    run(options)
