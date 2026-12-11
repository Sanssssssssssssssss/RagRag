"""Repeat concrete source-repair workflows through the public ArchiveQA service."""

import argparse
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from experiment_resume import preserved_results, verify_runtime_sources

from ragrag.archive_qa import ArchiveQA
from ragrag.artifacts import fingerprint, write_json
from ragrag.generation import PROMPT_PROFILES
from ragrag.recovered_sources import load_recovery_catalog
from ragrag.settings import ROOT, provider_settings


def raw_token_present(value, text):
    """Match literal numeric tokens without treating prose commas as digits."""
    # A percent sign closes the numeric value. For bare numbers, only a comma
    # followed by another digit can extend a thousands-separated token.
    right = r"(?![\d.%])" if value.endswith("%") else r"(?![\d.]|,\d)"
    return bool(re.search(r"(?<![\d.\-−])(?<!\d,)" + re.escape(value) + right, text))


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = json.loads((ROOT / args.cases).read_text(encoding="utf-8"))
    variants = {}
    for specification in args.variants:
        name, directory = specification.split("=", 1)
        if name in variants:
            raise ValueError("Duplicate source variant name")
        paths = []
        if directory != "-":
            source = ROOT / directory
            candidates = load_recovery_catalog(source) if source.is_file() else list(source.rglob("manifest.json"))
            for case in cases:
                matches = [path for path in candidates
                           if json.loads(path.read_text(encoding="utf-8")).get("report_id") == case["report_id"]]
                if len(matches) != 1:
                    raise ValueError("Each case report needs exactly one source manifest in each overlay variant")
                if matches[0] not in paths:
                    paths.append(matches[0])
        variants[name] = paths
    identity = {
        "cases": cases, "case_hash": fingerprint(cases), "repetitions": args.repetitions,
        "model": provider_settings()["LLM_MODEL"],
        "prompt_profile": args.prompt_profile,
        "raw_token_policy": "literal-numeric-boundary-v2",
        "variants": {name: [json.loads(path.read_text(encoding="utf-8")) for path in paths]
                     for name, paths in variants.items()},
    }
    previous, resume = preserved_results(
        args.resume_from, identity, ["answers.jsonl"], ["variant", "id", "repeat"],
        legacy_defaults={"prompt_profile": "baseline"},
        allowed_keys={(variant, case["id"], repeat)
                      for variant in variants for case in cases for repeat in range(args.repetitions)})
    source_check = verify_runtime_sources(args.reference_runtime, [
        "src/ragrag/archive_qa.py", "src/ragrag/archive.py", "src/ragrag/evidence.py",
        "src/ragrag/generation.py", "src/ragrag/settings.py", "src/ragrag/structure.py",
        "src/ragrag/table_context.py", "src/ragrag/ocr.py",
    ], required=bool(args.resume_from))
    write_json(output / "commitment.json", {
        **identity, "resume": resume, "source_verification": source_check,
        "boundary": "Actual public ArchiveQA calls on source-diagnostic scenarios. Selected original PDF "
        "cells and policy clauses were visually inspected by the agent, not an independent human. "
        "Required fact strings and citation IDs are mechanical checks, not full factual-accuracy judgments. "
        "Target pages and expected strings are withheld from the service. Failed and repeated responses are retained.",
    })
    if args.prepare_only:
        return
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    jobs = [(variant, case, repeat) for variant in variants for case in cases for repeat in range(args.repetitions)]
    jobs.sort(key=lambda row: fingerprint([row[0], row[1]["id"], row[2]]))

    def evaluate(job):
        variant, case, repeat = job
        old = previous.get((variant, case["id"], repeat))
        if old is not None:
            return old
        receipt = {"id": case["id"], "variant": variant, "repeat": repeat, "fact_string_check": False}
        try:
            with ArchiveQA(aliases_path=ROOT / args.aliases, recovered_manifests=variants[variant],
                           edge_policy="facts", prompt_profile=args.prompt_profile) as runtime:
                answer = runtime.ask(case["question"], capture_evidence=True)
            evidence = {row["page_id"]: row["text"] for row in answer.get("evidence", [])}
            cited = answer.get("citations", [])
            citation_valid = bool(cited) and set(cited) <= evidence.keys() and not answer.get("invalid_citations")
            text = answer.get("answer", "")
            groups = [any(term in text for term in group) for group in case.get("required_groups", [])]
            groups.extend(bool(re.search(pattern, text)) for pattern in case.get("required_patterns", []))
            source_text = "\n".join(evidence[pid] for pid in cited if pid in evidence)
            present = {value: raw_token_present(value, source_text) for value in case.get("raw_values", [])}
            receipt.update(
                result=answer, fact_groups=groups, citation_ids_valid=citation_valid,
                fact_string_check=(all(groups) and citation_valid
                                   and answer.get("abstain") is case.get("expected_abstain", False)),
                labelled_pages_retrieved=set(case["gold_pages"]) <=
                {row["page_id"] for row in answer.get("retrieved_pages", [])[:8]},
                raw_tokens_in_cited_sources=present,
                all_reference_tokens_present=all(present.values()) if present else None,
            )
        except Exception as error:
            receipt["error"] = type(error).__name__
        return receipt

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        with (output / "answers.jsonl").open("w", encoding="utf-8") as stream:
            for number, future in enumerate(as_completed([executor.submit(evaluate, job) for job in jobs]), 1):
                row = future.result()
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 12 == 0 or number == len(jobs):
                    print(json.dumps({"completed": number, "total": len(jobs)}), flush=True)
    summary = {}
    for variant in variants:
        subset = [row for row in rows if row["variant"] == variant]
        summary[variant] = {
            "responses": len(subset), "errors": sum("error" in row for row in subset),
            "fact_string_check": sum(row["fact_string_check"] for row in subset),
            "correct_strings_but_source_tokens_absent": sum(
                row["fact_string_check"] and row.get("all_reference_tokens_present") is False for row in subset),
            "all_repetitions_fact_strings_pass": sum(
                all(row["fact_string_check"] for row in subset if row["id"] == case["id"]) for case in cases),
        }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--variants", nargs="+", required=True,
                        help="name=overlay-directory, name=recovery-catalog.json, or original=-")
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--prompt-profile", choices=list(PROMPT_PROFILES), default="baseline")
    parser.add_argument("--resume-from")
    parser.add_argument("--reference-runtime")
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
