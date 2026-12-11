"""Measure answer quality and usage as the number of frozen evidence pages varies."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from experiment_resume import preserved_results, verify_runtime_sources
from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.generation import SYSTEM_PROMPT, AnswerGenerator
from ragrag.metrics import answer_metrics
from ragrag.settings import ROOT, provider_settings


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    queries = read_jsonl(ROOT / f"data/prepared/cfqa-v4/{args.split}.jsonl")
    retrieval = read_jsonl(ROOT / args.retrieval)
    lookup = {row["id"]: row for row in retrieval}
    if len(lookup) != len(retrieval) or set(lookup) != {q["id"] for q in queries}:
        raise ValueError("Frozen retrieval and company-split questions differ")
    if len(set(args.top_k)) != len(args.top_k) or not all(1 <= k <= 24 for k in args.top_k):
        raise ValueError("Choose distinct evidence page budgets between 1 and 24")
    contexts, plans = {}, []
    for query in queries:
        row = lookup[query["id"]]
        if row.get("error") or row["question"] != query["question"]:
            raise ValueError("Frozen retrieval has errors or a different question")
        documents = [Document.from_dict(doc) for doc in row["documents"]]
        if len({doc.meta["page_id"] for doc in documents}) != len(documents):
            raise ValueError("Budget comparison requires unique ranked source pages")
        for k in args.top_k:
            chosen = documents[:k]
            contexts[(query["id"], k)] = chosen
            evidence = [{"page_id": doc.meta["page_id"], "text": doc.content[:10000]} for doc in chosen]
            ids = {page["page_id"] for page in evidence}
            gold = set(query["gold_pages"])
            plans.append({
                "id": query["id"], "stock_code": query["stock_code"], "top_k": k,
                "actual_pages": len(chosen), "evidence_hash": fingerprint(evidence),
                "context_characters": sum(len(page["text"]) for page in evidence),
                "gold_page_recall": len(ids & gold) / len(gold),
            })
    plan_index = {(row["id"], row["top_k"]): row for row in plans}
    write_jsonl(output / "contexts.jsonl", plans)
    arms = [f"k{k}/r{repeat}" for k in args.top_k for repeat in range(args.repetitions)]
    identity = {
        "split": args.split, "questions": len(queries), "queries_hash": fingerprint(queries),
        "retrieval": args.retrieval, "retrieval_hash": fingerprint(retrieval),
        "top_k": args.top_k, "repetitions": args.repetitions, "arms": arms,
        "model": provider_settings()["LLM_MODEL"], "prompt_hash": fingerprint(SYSTEM_PROMPT),
        "output_tokens": 4096, "length_retry_tokens": 8192, "page_character_cap": 10000,
    }
    previous, resume = preserved_results(
        args.resume_from, identity, [f"{arm}/answers.jsonl" for arm in arms], ["arm", "id"],
        allowed_keys={(arm, query["id"]) for arm in arms for query in queries})
    source_check = verify_runtime_sources(args.reference_runtime, [
        "src/ragrag/generation.py", "src/ragrag/settings.py"], required=bool(args.resume_from))
    write_json(output / "commitment.json", {
        **identity, "resume": resume, "source_verification": source_check,
        "boundary": "Only the number of evidence pages changes; frozen page ranking, source content, "
        "prompt and model stay fixed. Repetitions are new calls in deterministic shuffled order, not model seeds. "
        "Reference answers never enter prompts. String metrics and model reviews are not human factual accuracy.",
    })
    if args.prepare_only:
        return
    jobs = [(query, k, repeat) for query in queries for k in args.top_k for repeat in range(args.repetitions)]
    jobs.sort(key=lambda item: fingerprint(["context-budget-v1", item[0]["id"], item[1], item[2]]))

    def generate(job):
        query, k, repeat = job
        row = {key: query[key] for key in ("id", "stock_code", "question", "gold_pages")}
        row.update(arm=f"k{k}/r{repeat}", top_k=k, repeat=repeat, reference_answer=query["answer"],
                   evidence_hash=plan_index[(query["id"], k)]["evidence_hash"])
        old = previous.get((row["arm"], query["id"]))
        if old is not None:
            if old["question"] != query["question"] or old["evidence_hash"] != row["evidence_hash"]:
                raise ValueError("Preserved generation input changed")
            return old
        generator = AnswerGenerator(4096)
        try:
            answer = generator.answer(query["question"], contexts[(query["id"], k)], top_k=k, capture_evidence=True)
            if fingerprint(answer["evidence"]) != row["evidence_hash"]:
                raise ValueError("Actual generation evidence differs from the frozen page budget")
            row.update(answer, metrics=answer_metrics(
                answer["answer"], query["answer"], answer["citations"], query["gold_pages"]))
        except Exception as error:
            row["error"] = type(error).__name__
        finally:
            generator.close()
        return row

    results = {arm: [] for arm in arms}
    for arm in arms:
        (output / arm).mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for number, future in enumerate(as_completed([executor.submit(generate, job) for job in jobs]), 1):
            row = future.result()
            results[row["arm"]].append(row)
            with (output / row["arm"] / "answers.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if number % 50 == 0 or number == len(jobs):
                print(json.dumps({"generated": number, "total": len(jobs)}), flush=True)
    summary = {}
    for arm, rows in results.items():
        good = [row for row in rows if "error" not in row]
        summary[arm] = {
            "responses": len(rows), "errors": len(rows) - len(good),
            "parse_errors": sum(bool(row.get("parse_error")) for row in rows),
            "abstentions": sum(bool(row.get("abstain")) for row in rows),
            "invalid_citation_answers": sum(bool(row.get("invalid_citations")) for row in rows),
            "truncated_context_answers": sum(bool(row.get("truncated_context_pages")) for row in rows),
            "reported_successful_tokens": sum(row.get("usage", {}).get("total_tokens", 0) for row in good),
            "mean_context_characters": float(np.mean([row["context_characters"] for row in good])) if good else None,
            "generation_p50_ms": float(np.median([row["generation_ms"] for row in good])) if good else None,
            "generation_p95_ms": float(np.percentile([row["generation_ms"] for row in good], 95)) if good else None,
            "metrics_errors_zero": {
                metric: sum(row["metrics"][metric] for row in good) / len(rows)
                for metric in ("character_f1", "citation_page_precision", "citation_page_recall")
            },
        }
    write_json(output / "generation-summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "dev", "test"], default="train")
    parser.add_argument("--retrieval", required=True)
    parser.add_argument("--top-k", nargs="+", type=int, default=[4, 8, 12, 16])
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--resume-from")
    parser.add_argument("--reference-runtime")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
