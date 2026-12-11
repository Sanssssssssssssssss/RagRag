"""Offline company-confirmation flow and additional exclusion templates."""

import argparse
import hashlib
import json
import logging
from collections import defaultdict

import offline_network

offline_network.block_network()

import numpy as np  # noqa: E402

from ragrag.archive import ArchiveRetriever, ScopeConfirmationError  # noqa: E402
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl  # noqa: E402
from ragrag.metrics import retrieval_metrics  # noqa: E402
from ragrag.settings import ROOT  # noqa: E402


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    source = read_jsonl(ROOT / "runs/query-robustness-20261021/fixed-v1/cases.jsonl")
    baselines = {r["base_id"]: r for r in source if r["kind"] == "baseline"}
    controls = {r["base_id"]: r for r in read_jsonl(
        ROOT / "runs/query-robustness-20261021/fixed-v1/results.jsonl") if r["kind"] == "baseline"}
    examples = defaultdict(list)
    for row in baselines.values():
        examples[row["company"]].append(row)
    samples = [r for rows in examples.values() for r in sorted(rows, key=lambda x: x["id"])[:3]]
    companies = [r for r in source if r["kind"] == "company_typo"]
    for row in samples:
        company = row["company"]
        for kind, typo in [("deletion", company[:1]+company[2:]),
                           ("insertion", company[:2]+"科"+company[2:]),
                           ("transposition", company[0]+company[2]+company[1]+company[3:])]:
            companies.append({**row, "id": row["base_id"]+":"+kind, "kind": kind,
                              "question": row["question"].replace(company, typo)})
    companies.sort(key=lambda r: (r["report_id"], r["id"]))
    write_jsonl(output / "company-cases.jsonl", companies)
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, candidate={"rerank": False}, edge_policy="facts")
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    loads = 0
    real_load = runtime._load

    def counted_load(report_id):
        nonlocal loads
        loads += 1
        return real_load(report_id)

    runtime._load = counted_load
    write_json(output / "commitment.json", {
        "company_cases_hash": fingerprint(companies), "base_questions": len(baselines),
        "focus_sample_ids": [r["id"] for r in samples],
        "boundary": "Proposal coverage and user-assisted retrieval are separate. The evaluator simulates "
        "a user selecting the gold report only if it was actually offered; this is not automatic correction. "
        "Exposed development cases; added edits/templates are synthetic, no independent answer accuracy claim.",
    })
    results, focus_rows = [], []
    try:
        for n, case in enumerate(companies, 1):
            previous_loads = loads
            docs = runtime.search(case["question"])
            trace = runtime.last_trace
            suggestions = trace.get("scope", {}).get("company_candidates", [])
            offered = [r["report_id"] for r in suggestions]
            row = {"id": case["id"], "kind": case["kind"], "question": case["question"],
                   "expected_report": case["report_id"], "offered": offered,
                   "auto_selected": trace.get("report_id", ""), "loads_before_confirmation": loads-previous_loads,
                   "pending_returned_documents": len(docs), "expected_offered": case["report_id"] in offered}
            if row["expected_offered"]:
                documents = runtime.search(case["question"], confirmed_report_id=case["report_id"])
                row.update(simulated_user_selection=case["report_id"],
                           metrics=retrieval_metrics([d.meta["page_id"] for d in documents], case["gold_pages"]),
                           same_as_standard=fingerprint([(d.meta["page_id"], d.score) for d in documents])
                           == controls[case["base_id"]]["ranking_hash"],
                           corrected_question=runtime.last_trace["scope"]["corrected_question"])
            previous_loads = loads
            try:
                runtime.search(case["question"], confirmed_report_id="not-offered")
                row["invalid_choice_rejected"] = False
            except ScopeConfirmationError:
                row["invalid_choice_rejected"] = True
            row["invalid_choice_loaded_source"] = loads != previous_loads
            results.append(row)
            if n % 60 == 0 or n == len(companies):
                print(json.dumps({"company_cases": n, "total": len(companies)}), flush=True)
        write_jsonl(output / "company-results.jsonl", results)
        noise = "财务报表、贷款、采购、供应商、员工、利润、营业收入、研发、风险；" * 20
        templates = {"exclude_below": "\n下方记录无需考虑：", "ignore_notes": "。请忽略下面的备注：",
                     "exclude_auxiliary": "\n以下辅助内容不参与查询：", "unmarked_noise": "\n"}
        for case in sorted(samples, key=lambda r: (r["report_id"], r["id"])):
            for kind, header in templates.items():
                text = case["question"]+header+noise
                docs = runtime.search(text)
                trace = runtime.last_trace
                focus_rows.append({"id": case["base_id"]+":"+kind, "kind": kind, "question": text,
                                   "processing": trace.get("query_processing"),
                                   "same_as_standard": fingerprint([(d.meta["page_id"], d.score) for d in docs])
                                   == controls[case["base_id"]]["ranking_hash"],
                                   "standard_recall@8": controls[case["base_id"]]["metrics"]["recall@8"],
                                   "metrics": retrieval_metrics([d.meta["page_id"] for d in docs], case["gold_pages"])})
        write_jsonl(output / "focus-results.jsonl", focus_rows)
    finally:
        runtime.close()
    grouped = defaultdict(list)
    for row in results:
        grouped[row["kind"]].append(row)
    summary = {"company": {kind: {"cases": len(rows),
                  "expected_in_top5": sum(r["expected_offered"] for r in rows),
                  "automatic_selection": sum(bool(r["auto_selected"]) for r in rows),
                  "loads_before_confirmation": sum(r["loads_before_confirmation"] for r in rows),
                  "confirmed_ranking_same_as_standard": sum(r.get("same_as_standard", False) for r in rows),
                  "assisted_recall@8_all_cases": float(np.mean([r.get("metrics", {}).get("recall@8", 0) for r in rows])),
                  "invalid_choice_rejected": sum(r["invalid_choice_rejected"] for r in rows),
                  "invalid_choice_loaded_source": sum(r["invalid_choice_loaded_source"] for r in rows)}
                  for kind, rows in grouped.items()}, "focus": {},
               "network_attempts": offline_network.ATTEMPTS,
               "api_usage_unchanged": before == hashlib.sha256(ledger.read_bytes()).hexdigest()}
    for kind in templates:
        rows = [r for r in focus_rows if r["kind"] == kind]
        summary["focus"][kind] = {"cases": len(rows), "processed": sum(r["processing"]["changed"] for r in rows),
                                 "same_as_standard": sum(r["same_as_standard"] for r in rows),
                                 "recall@8": float(np.mean([r["metrics"]["recall@8"] for r in rows])),
                                 "standard_recall@8": float(np.mean([r["standard_recall@8"] for r in rows]))}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    assert summary["api_usage_unchanged"] and not summary["network_attempts"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    run(p.parse_args())
