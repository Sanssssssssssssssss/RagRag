"""Repeated prompt comparison with identical captured retrieval contexts."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack

from experiment_resume import preserved_results, verify_runtime_sources
from haystack import Document

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.generation import PROMPT_PROFILES, AnswerGenerator
from ragrag.settings import ROOT, provider_settings


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    source = read_jsonl(ROOT / args.source)
    if any(row.get("error") or not row.get("evidence") for row in source):
        raise ValueError("Repeated comparison requires complete captured evidence")
    split = read_jsonl(ROOT / f"data/prepared/cfqa-v4/{args.split}.jsonl")
    if len({row["id"] for row in source}) != len(source) or {
        row["id"] for row in source
    } != {row["id"] for row in split}:
        raise ValueError("Captured contexts differ from the declared company split")
    by_id = {row["id"]: row for row in split}
    if any(row["question"] != by_id[row["id"]]["question"] for row in source):
        raise ValueError("Captured question changed")
    profiles = ("baseline", "source-v2")
    identity = {
        "source": args.source, "source_hash": fingerprint(source), "questions": len(source),
        "model": provider_settings()["LLM_MODEL"], "profiles": PROMPT_PROFILES, "repetitions": args.repetitions,
        "company_split": args.split, "split_hash": fingerprint(split),
    }
    previous, resume = preserved_results(
        args.resume_from, identity,
        [f"{profile}/r{repeat}/answers.jsonl" for profile in profiles for repeat in range(args.repetitions)],
        ["profile", "repeat", "id"],
        allowed_keys={(profile, repeat, row["id"])
                      for profile in profiles for repeat in range(args.repetitions) for row in source})
    source_check = verify_runtime_sources(args.reference_runtime, [
        "src/ragrag/generation.py", "src/ragrag/settings.py"], required=bool(args.resume_from))
    write_json(output / "commitment.json", {
        **identity, "resume": resume, "source_verification": source_check,
        "boundary": "Repeated generation on the declared company split with fixed captured contexts. References are retained for "
                    "diagnostics but never enter prompts. Repeated API calls estimate output variation; no model "
                    "seed or deterministic-provider guarantee is assumed.",
    })
    if args.prepare_only:
        return
    jobs = [(row, profile, repeat) for row in source for profile in profiles for repeat in range(args.repetitions)]
    jobs.sort(key=lambda item: fingerprint(["prompt-repetition-v1", item[0]["id"], item[1], item[2]]))

    def generate(job):
        row, profile, repeat = job
        old = previous.get((profile, repeat, row["id"]))
        if old is not None:
            if old["source_answer_hash"] != fingerprint(row):
                raise ValueError("Preserved generation source changed")
            return old
        result = {key: row[key] for key in ("id", "stock_code", "question", "gold_pages", "reference_answer")}
        result.update(profile=profile, repeat=repeat, source_answer_hash=fingerprint(row))
        generator = AnswerGenerator(4096, prompt_profile=profile)
        try:
            docs = [Document(id=evidence["page_id"], content=evidence["text"],
                             meta={"page_id": evidence["page_id"], "context_enriched": True})
                    for evidence in row["evidence"]]
            answer = generator.answer(row["question"], docs, top_k=len(docs), capture_evidence=True)
            if answer["evidence"] != row["evidence"]:
                raise ValueError("The repeated generation context changed")
            result.update(answer)
        except Exception as error:
            result["error"] = type(error).__name__
        finally:
            generator.close()
        return result

    results = []
    with ExitStack() as stack:
        streams = {}
        for profile in profiles:
            for repeat in range(args.repetitions):
                directory = output / profile / f"r{repeat}"
                directory.mkdir(parents=True)
                streams[(profile, repeat)] = stack.enter_context((directory / "answers.jsonl").open("w", encoding="utf-8"))
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for number, future in enumerate(as_completed([executor.submit(generate, job) for job in jobs]), 1):
                row = future.result()
                results.append(row)
                stream = streams[(row["profile"], row["repeat"])]
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 25 == 0 or number == len(jobs):
                    print(json.dumps({"generated": number, "total": len(jobs)}), flush=True)
    summary = {}
    for profile in profiles:
        selected = [row for row in results if row["profile"] == profile]
        variants = {}
        for row in selected:
            variants.setdefault(row["id"], set()).add(row.get("answer", "ERROR"))
        summary[profile] = {
            "calls": len(selected), "errors": sum("error" in row for row in selected),
            "parse_errors": sum(bool(row.get("parse_error")) for row in selected),
            "abstentions": dict(Counter(row["repeat"] for row in selected if row.get("abstain"))),
            "invalid_citation_cases": sum(bool(row.get("invalid_citations")) for row in selected),
            "questions_with_different_answer_text": sum(len(values) > 1 for values in variants.values()),
        }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--split", choices=["train", "dev"], default="train")
    parser.add_argument("--output", required=True)
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resume-from")
    parser.add_argument("--reference-runtime")
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
