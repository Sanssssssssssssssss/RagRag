"""Preserve first-pass results and retry only length failures with identical evidence."""

import argparse
import json
from types import SimpleNamespace

from benchmark_answers import prepare

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.generation import SYSTEM_PROMPT, AnswerGenerator
from ragrag.metrics import answer_metrics
from ragrag.settings import ROOT


def run(args):
    root, output = ROOT / args.source, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    commitment = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    if commitment["prompt_hash"] != fingerprint(SYSTEM_PROMPT):
        raise ValueError("Original generation prompt changed")
    queries, prepared, hashes = prepare(SimpleNamespace(
        dataset=commitment["dataset"], split=commitment["split"],
        control=commitment["retrieval"]["control"]["path"],
        reranked=commitment["retrieval"]["reranked"]["path"]))
    if hashes != commitment["retrieval"] or fingerprint(queries) != commitment["queries_hash"]:
        raise ValueError("Original questions or retrieval changed")
    contexts = {query["id"]: (query, docs, keys) for query, docs, keys, _ in prepared}
    receipt = {
        "source": args.source, "policy": "Retry each length failure once at 16384 output tokens. "
        "All successful first-pass rows are retained unchanged. Original run remains primary.",
        "original_commitment_hash": fingerprint(commitment), "arms": {},
    }
    write_json(output / "commitment.json", {**commitment, "recovery": receipt["policy"], "original": args.source})
    generator = AnswerGenerator(16384, retry_on_length=False)
    try:
        for arm in commitment["arms"]:
            original = read_jsonl(root / arm / "answers.jsonl")
            result, retries = [], []
            for row in original:
                if row.get("error") != "LengthFinishReasonError":
                    result.append(row)
                    continue
                query, docs, keys = contexts[row["id"]]
                if keys[arm] != row["context_hash"]:
                    raise ValueError("Retry evidence differs from the failed request")
                updated = {key: value for key, value in row.items() if key != "error"}
                updated["first_pass_error"] = row["error"]
                try:
                    answer = generator.answer(
                        query["question"], docs[arm], top_k=len(docs[arm]), capture_evidence=True)
                    actual = fingerprint([(page["page_id"], page["text"]) for page in answer["evidence"]])
                    if actual != row["context_hash"]:
                        raise ValueError("Actual retry evidence differs from committed evidence")
                    updated.update(answer, metrics=answer_metrics(
                        answer["answer"], query["answer"], answer["citations"], query["gold_pages"]))
                except Exception as error:
                    updated["error"] = type(error).__name__
                result.append(updated)
                retries.append({"id": row["id"], "error": updated.get("error")})
                print(json.dumps({"arm": arm, **retries[-1]}), flush=True)
            write_jsonl(output / arm / "answers.jsonl", result)
            receipt["arms"][arm] = {
                "source_hash": fingerprint(original), "result_hash": fingerprint(result), "retries": retries,
                "first_pass_errors": sum(bool(row.get("error")) for row in original),
                "remaining_errors": sum(bool(row.get("error")) for row in result),
                "successful_first_pass_unchanged": all(
                    before == after for before, after in zip(original, result, strict=True) if not before.get("error")),
            }
            write_json(output / "recovery.json", receipt)
    finally:
        generator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
