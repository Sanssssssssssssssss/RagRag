"""Run explicit multi-report enterprise workflows with retained evidence."""

import argparse
import json
import logging

from ragrag.archive_qa import ArchiveQA
from ragrag.artifacts import fingerprint, write_json
from ragrag.settings import ROOT, provider_settings


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = json.loads((ROOT / args.cases).read_text(encoding="utf-8"))
    if args.case_ids:
        requested = set(args.case_ids)
        cases = [case for case in cases if case["id"] in requested]
        if {case["id"] for case in cases} != requested:
            raise ValueError("Requested comparison cases are missing")
    write_json(output / "commitment.json", {
        "cases": cases, "case_hash": fingerprint(cases), "pages_per_report": args.pages_per_report,
        "source_context": args.source_context, "prompt_profile": args.prompt_profile,
        "recovered_manifests": args.recovered_manifests,
        "model": provider_settings()["LLM_MODEL"],
        "boundary": "Explicit report lists supplied by this scenario set. No automatic multi-entity routing "
                    "claim. Answers require source and arithmetic review; execution success is not accuracy.",
    })
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    results = []
    with ArchiveQA(aliases_path=ROOT / args.aliases, edge_policy="facts", max_tokens=8192,
                   prompt_profile=args.prompt_profile,
                   recovered_manifests=[ROOT / path for path in args.recovered_manifests]) as service:
        with (output / "answers.jsonl").open("w", encoding="utf-8") as stream:
            for case in cases:
                result = {"id": case["id"], "question": case["question"], "selected_reports": case["reports"]}
                try:
                    answer = service.compare(case["question"], case["reports"],
                                             pages_per_report=args.pages_per_report,
                                             source_context=args.source_context, capture_evidence=True)
                    result.update(answer)
                    if case.get("expected_status"):
                        result["boundary_check"] = answer["status"] == case["expected_status"]
                except Exception as error:
                    result["error"] = type(error).__name__
                results.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                print(json.dumps({key: result[key] for key in ("id", "status", "error", "boundary_check")
                                  if key in result}), flush=True)
    summary = {"cases": len(results), "errors": sum("error" in row for row in results),
               "boundary_checks": [row.get("boundary_check") for row in results if "boundary_check" in row],
               "invalid_citation_cases": sum(bool(row.get("invalid_citations")) for row in results)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--cases", default="configs/public_comparison_scenarios.json")
    parser.add_argument("--case-ids", nargs="+")
    parser.add_argument("--recovered-manifests", nargs="*", default=[])
    parser.add_argument("--pages-per-report", type=int, default=4)
    parser.add_argument("--source-context", action="store_true")
    parser.add_argument("--prompt-profile", choices=["baseline", "source-v2"], default="baseline")
    run(parser.parse_args())
