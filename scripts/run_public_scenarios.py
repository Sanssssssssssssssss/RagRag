"""Run practical annual-report workflows and check routing/source boundaries."""

import argparse
import json
import logging
import time

from ragrag.archive_qa import ArchiveQA
from ragrag.artifacts import fingerprint, write_json
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    cases = json.loads((ROOT / "configs/public_scenarios.json").read_text(encoding="utf-8"))
    if args.only:
        requested = set(args.only.split(","))
        cases = [case for case in cases if case["id"] in requested]
        if {case["id"] for case in cases} != requested:
            raise ValueError("Unknown practical scenario ID")
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    write_json(output / "commitment.json", {
        "cases": cases, "case_hash": fingerprint(cases), "aliases": args.aliases,
        "boundary": "Practical workflow and source/routing checks; no factual accuracy claim from status alone.",
    })
    results = []
    with ArchiveQA(aliases_path=ROOT / args.aliases) as service:
        with (output / "answers.jsonl").open("w", encoding="utf-8") as stream:
            for case in cases:
                started = time.perf_counter()
                try:
                    answer = service.ask(case["question"], capture_evidence=True)
                    report_ok = (answer.get("retrieval", {}).get("report_id") == case["report_id"]
                                 if "report_id" in case else answer["status"] == case["expected_status"])
                    citation_ok = not (answer.get("invalid_citations") or answer.get("parse_error"))
                    result = {**case, **answer, "routing_or_boundary_pass": report_ok,
                              "citation_format_pass": citation_ok}
                except Exception as error:
                    result = {**case, "error": type(error).__name__, "routing_or_boundary_pass": False}
                result["seconds"] = time.perf_counter() - started
                results.append(result)
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                stream.flush()
                print(json.dumps({"case": case["id"], "status": result.get("status"),
                                  "routing_pass": result["routing_or_boundary_pass"]}), flush=True)
    summary = {"cases": len(results), "errors": sum("error" in r for r in results),
               "routing_or_boundary_pass": sum(r["routing_or_boundary_pass"] for r in results),
               "abstentions": sum(r.get("abstain", False) for r in results)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--only", default="")
    run(parser.parse_args())
