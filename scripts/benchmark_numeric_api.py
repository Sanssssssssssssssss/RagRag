"""Repeated real calls through the public NumericQA service, with fixed source scenarios."""

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal

from experiment_resume import preserved_results, verify_runtime_sources

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.numeric_qa import NumericQA
from ragrag.settings import ROOT, provider_settings


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = read_jsonl(ROOT / args.cases / "cases.jsonl")
    audit = json.loads((ROOT / args.contract_audit).read_text(encoding="utf-8"))
    if audit["case_hash"] != fingerprint(cases):
        raise ValueError("Task contract audit belongs to different cases")
    valid = {row["id"]: row["valid"] for row in audit["results"]}
    identity = {
        "cases": args.cases, "case_hash": fingerprint(cases), "model": provider_settings()["LLM_MODEL"],
        "contract_audit": audit, "repetitions": args.repetitions, "honor_pdf_page": args.honor_pdf_page,
        "selection_profile": args.selection_profile,
        "verify_statement_scope": args.verify_statement_scope,
        "contract_headers": args.contract_headers,
        "include_statement_pages": args.include_statement_pages,
        "statement_context_limit": args.statement_context_limit,
        "statement_context_policy": args.statement_context_policy,
        "include_scope_ranges": args.include_scope_ranges,
        "index_table_columns": args.index_table_columns,
    }
    previous, resume = preserved_results(
        args.resume_from, identity, ["answers.jsonl"], ["id", "repeat"],
        legacy_defaults={"verify_statement_scope": False, "contract_headers": False,
                         "include_statement_pages": False, "statement_context_limit": 16,
                         "statement_context_policy": "scope-all", "include_scope_ranges": False,
                         "index_table_columns": False},
        allowed_keys={(case["id"], repeat) for case in cases for repeat in range(args.repetitions)})
    source_check = verify_runtime_sources(args.reference_runtime, [
        "src/ragrag/numeric_qa.py", "src/ragrag/numeric_evidence.py", "src/ragrag/archive.py",
        "src/ragrag/evidence.py", "src/ragrag/generation.py", "src/ragrag/settings.py",
        "src/ragrag/table_context.py", "src/ragrag/structure.py",
        "src/ragrag/statement_scope.py",
    ], required=bool(args.resume_from))
    write_json(output / "commitment.json", {
        **identity, "resume": resume, "source_verification": source_check,
        "boundary": "End-to-end calls through the public NumericQA service on source-derived template questions. "
        "Explicit-page behavior is separately declared. The service sees only each question and report sources, never expected "
        "values/cells. Original expected-success denominator and current-contract behavior are reported separately. "
        "Each call creates its own service; timings include report loading and mixed disk caches.",
    })
    if args.prepare_only:
        return
    jobs = [(case, repeat) for case in cases for repeat in range(args.repetitions)]
    jobs.sort(key=lambda item: fingerprint([item[0]["id"], item[1], "numeric-public-api-v1"]))
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)

    def evaluate(job):
        case, repeat = job
        old = previous.get((case["id"], repeat))
        if old is not None:
            return old
        row = {"id": case["id"], "repeat": repeat, "stock_code": case["stock_code"],
               "contract_valid": valid[case["id"]], "verified_correct": False, "contract_behavior_correct": False}
        try:
            with NumericQA(aliases_path=ROOT / args.aliases, honor_pdf_page=args.honor_pdf_page,
                           selection_profile=args.selection_profile,
                           verify_statement_scope=args.verify_statement_scope,
                           contract_headers=args.contract_headers,
                           include_statement_pages=args.include_statement_pages,
                           statement_context_limit=args.statement_context_limit,
                           statement_context_policy=args.statement_context_policy,
                           include_scope_ranges=args.include_scope_ranges,
                           index_table_columns=args.index_table_columns) as runtime:
                answer = runtime.ask(case["question"])
            row["result"] = answer
            selected = [{key: cell[key] for key in ("page_id", "row", "column")} for cell in answer.get("cells", [])]
            correct = (answer.get("status") == "calculated_from_source_cells"
                       and answer.get("unit") == case["expected_unit"]
                       and Decimal(answer["value"]) == Decimal(case["expected_value"])
                       and selected == case["expected_cells"]
                       and set(case["source_page_ids"]) <= set(answer["citations"]))
            row["verified_correct"] = correct
            row["contract_behavior_correct"] = (correct if valid[case["id"]] else
                                                answer.get("status") == "calculation_not_supported")
        except Exception as error:
            row["error"] = type(error).__name__
        return row

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        with (output / "answers.jsonl").open("w", encoding="utf-8") as stream:
            for number, future in enumerate(as_completed([executor.submit(evaluate, job) for job in jobs]), 1):
                row = future.result()
                results.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 25 == 0 or number == len(jobs):
                    print(json.dumps({"completed": number, "total": len(jobs)}), flush=True)
    summary = {
        "cases": len(cases), "calls": len(results), "errors": sum("error" in row for row in results),
        "valid_contract_cases": sum(valid.values()), "contract_invalid_cases": len(cases) - sum(valid.values()),
        "verified_correct_original_denominator": sum(row["verified_correct"] for row in results),
        "contract_behavior_correct": sum(row["contract_behavior_correct"] for row in results),
        "all_repetitions_contract_correct_cases": sum(
            all(row["contract_behavior_correct"] for row in results if row["id"] == case["id"]) for case in cases),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", required=True)
    parser.add_argument("--contract-audit", required=True)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--honor-pdf-page", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--selection-profile", choices=["baseline", "report-scope-v1"], default="baseline")
    parser.add_argument("--verify-statement-scope", action="store_true")
    parser.add_argument("--contract-headers", action="store_true")
    parser.add_argument("--include-statement-pages", action="store_true")
    parser.add_argument("--statement-context-limit", type=int, choices=range(1, 25), default=16)
    parser.add_argument("--statement-context-policy", choices=["scope-all", "scope-and-label"], default="scope-all")
    parser.add_argument("--include-scope-ranges", action="store_true")
    parser.add_argument("--index-table-columns", action="store_true")
    parser.add_argument("--resume-from")
    parser.add_argument("--reference-runtime")
    parser.add_argument("--prepare-only", action="store_true")
    run(parser.parse_args())
