"""Retry only output-length failures from stored source-overlay retrieval evidence."""

import argparse
import hashlib
import json
from pathlib import Path

from haystack import Document

import ragrag.generation
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.generation import SYSTEM_PROMPT, AnswerGenerator
from ragrag.settings import ROOT, provider_settings


def run(args):
    source, output = ROOT / args.source, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    commitment = json.loads((source / "commitment.json").read_text(encoding="utf-8"))
    frozen = json.loads((ROOT / args.source_runtime / "runtime.json").read_text(encoding="utf-8"))
    actual_code_hash = hashlib.sha256(Path(ragrag.generation.__file__).read_bytes()).hexdigest()
    if actual_code_hash != frozen["source_files"]["src/ragrag/generation.py"]:
        raise ValueError("Original message-building code changed")
    if commitment["model"] != provider_settings()["LLM_MODEL"]:
        raise ValueError("Original generation model changed")
    receipt = {
        "source": args.source, "source_runtime": args.source_runtime, "arms": {},
        "policy": "Retry only LengthFinishReasonError once with 16384 output tokens and identical stored "
                  "documents/message construction. Other failures are retained. Original run remains primary.",
    }
    write_json(output / "commitment.json", {**commitment, "recovery": receipt["policy"], "original": args.source})
    generator = AnswerGenerator(16384, retry_on_length=False)
    try:
        for arm in commitment["arms"]:
            original = read_jsonl(source / arm / "answers.jsonl")
            retrieval = {row["id"]: row for row in read_jsonl(source / arm / "retrieval.jsonl")}
            result, retries = [], []
            for row in original:
                if not row.get("error") and row["prompt_hash"] != fingerprint(SYSTEM_PROMPT):
                    raise ValueError("Original generation system prompt changed")
                if row.get("error") != "LengthFinishReasonError":
                    result.append(row)
                    continue
                selected = retrieval[row["id"]]
                if selected["question"] != row["question"]:
                    raise ValueError("Stored retrieval question differs from generation")
                documents = [Document.from_dict(doc) for doc in selected["documents"]]
                expected, seen = [], set()
                for doc in documents:
                    pid = doc.meta["page_id"]
                    if pid in seen:
                        continue
                    seen.add(pid)
                    expected.append({"page_id": pid, "text": doc.content[:10000]})
                    if len(expected) == 8:
                        break
                updated = {key: value for key, value in row.items() if key != "error"}
                updated.update(first_pass_error=row["error"], expected_context_hash=fingerprint(expected))
                try:
                    answer = generator.answer(row["question"], documents, capture_evidence=True)
                    if answer["evidence"] != expected:
                        raise ValueError("Retry evidence differs from original message construction")
                    updated.update(answer)
                except Exception as error:
                    updated["error"] = type(error).__name__
                result.append(updated)
                retries.append({"id": row["id"], "error": updated.get("error"),
                                "context_hash": fingerprint(expected)})
                print(json.dumps({"arm": arm, **retries[-1]}), flush=True)
            write_jsonl(output / arm / "answers.jsonl", result)
            receipt["arms"][arm] = {
                "source_hash": fingerprint(original), "result_hash": fingerprint(result), "retries": retries,
                "first_pass_errors": sum("error" in row for row in original),
                "remaining_errors": sum("error" in row for row in result),
                "successful_first_pass_unchanged": all(
                    before == after for before, after in zip(original, result, strict=True) if not before.get("error")),
            }
            write_json(output / "recovery.json", receipt)
    finally:
        generator.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--source-runtime", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
