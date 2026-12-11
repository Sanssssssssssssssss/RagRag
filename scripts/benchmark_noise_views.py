"""Offline, company-separated ablation of repeated-field retrieval views."""

import argparse
import hashlib
import json
import logging
import statistics
import time
from collections import defaultdict

import offline_network

offline_network.block_network()

from ragrag.archive import ArchiveRetriever  # noqa: E402
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl  # noqa: E402
from ragrag.metrics import retrieval_metrics  # noqa: E402
from ragrag.query_views import repeated_list_views  # noqa: E402
from ragrag.settings import ROOT  # noqa: E402
from ragrag.structure import page_rank_fusion  # noqa: E402

WEIGHTS = [1, 2, 4, 8]


def prepare():
    bases = [r for r in read_jsonl(ROOT / "runs/query-robustness-20261021/fixed-v1/cases.jsonl")
             if r["kind"] == "baseline"]
    codes = sorted({r["report_id"].split("-")[0] for r in bases},
                   key=lambda code: hashlib.sha256(code.encode()).hexdigest())
    selection_codes = codes[:len(codes)//2]
    a = "财务报表、贷款、采购、供应商、员工、利润、营业收入、研发、风险；"
    b = "治理,审计,税费,子公司,预算,现金流;"
    cases = []
    for row in bases:
        text = row["question"]
        variants = {
            "standard": text, "repeated_tail": text+"\n"+a*20,
            "repeated_prefix": a*12+"\n"+text,
            "repeated_lines": text+"\n"+("采购, 税费, 员工, 供应商\n"*10),
            "mixed_lists": text+"\n"+a*5+b*5,
            "two_repeats": text+"\n"+a*2,
            "plain_background": text+"\n"+("企业需要持续关注采购活动、年度预算执行、审计计划以及供应商往来。"*10),
        }
        for kind, question in variants.items():
            cases.append({**row, "id": row["base_id"]+":"+kind, "kind": kind, "question": question,
                          "split": "selection" if row["report_id"].split("-")[0] in selection_codes else "validation"})
    return cases, selection_codes, codes[len(codes)//2:]


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    cases, selection_codes, validation_codes = prepare()
    write_jsonl(output / "cases.jsonl", cases)
    methods = ["original", "deduplicated", "core_only", *[f"core_full_{w}" for w in WEIGHTS]]
    write_json(output / "commitment.json", {
        "cases_sha256": fingerprint(cases), "selection_companies": selection_codes,
        "validation_companies": validation_codes, "weights": WEIGHTS, "min_repeats": 3,
        "selection_rule": "Highest selection-company Recall@8 over four repeated-list kinds; "
                          "ties prefer lower core weight. Only fused methods eligible; core-only is diagnostic.",
        "boundary": "Synthetic variants of previously exposed development questions. Company-separated "
                    "validation is not a fresh unseen benchmark. Raw routing uses full input, never gold IDs. "
                    "Labels are inherited and some original labels are suspect. No generator or provider API.",
    })
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, candidate={"rerank": False}, edge_policy="facts")
    rows, timings = [], defaultdict(list)
    try:
        with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
            for n, case in enumerate(cases, 1):
                started = time.perf_counter()
                original = runtime.search(case["question"])
                resolved = runtime.last_trace.get("report_id", "")
                original_ms = 1000*(time.perf_counter()-started)
                plan = repeated_list_views(case["question"])
                alternatives = {"original": original}
                extra_ms = 0.0
                if plan["applied"] and resolved:
                    system = runtime.loaded[resolved].system
                    extra_start = time.perf_counter()
                    core = system.search(plan["core"], report_id=resolved)
                    extra_ms = 1000*(time.perf_counter()-extra_start)
                    alternatives["core_only"] = core
                    alternatives["deduplicated"] = system.search(plan["deduplicated"], report_id=resolved)
                    for weight in WEIGHTS:
                        alternatives[f"core_full_{weight}"] = page_rank_fusion(
                            [core, original], system.parents, weights=[weight, 1], k=30, top_k=48)
                else:
                    alternatives.update({name: original for name in methods[1:]})
                row = {"id": case["id"], "base_id": case["base_id"], "kind": case["kind"],
                       "split": case["split"], "resolved": resolved, "plan": plan,
                       "original_ms": original_ms, "core_extra_ms": extra_ms,
                       "methods": {method: {"metrics": retrieval_metrics([d.meta["page_id"] for d in docs],
                                                                         case["gold_pages"]),
                                            "ranking_hash": fingerprint([(d.meta["page_id"], d.score) for d in docs]),
                                            "pages": [d.meta["page_id"] for d in docs[:8]]}
                                   for method, docs in alternatives.items()}}
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                timings["original_ms"].append(original_ms)
                if plan["applied"]:
                    timings["core_extra_ms"].append(extra_ms)
                if n % 150 == 0 or n == len(cases):
                    stream.flush()
                    print(json.dumps({"completed": n, "total": len(cases)}), flush=True)
    finally:
        runtime.close()
    noisy_kinds = {"repeated_tail", "repeated_prefix", "repeated_lines", "mixed_lists"}
    selection = [r for r in rows if r["split"] == "selection" and r["kind"] in noisy_kinds]
    scores = {w: statistics.mean(r["methods"][f"core_full_{w}"]["metrics"]["recall@8"] for r in selection)
              for w in WEIGHTS}
    chosen = max(WEIGHTS, key=lambda w: (scores[w], -w))
    selected_method = f"core_full_{chosen}"
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["split"]+":"+row["kind"]].append(row)
    summary = {"selected_core_weight": chosen, "selection_scores": scores, "groups": {},
               "network_attempts": offline_network.ATTEMPTS,
               "api_usage_unchanged": before == hashlib.sha256(ledger.read_bytes()).hexdigest(),
               "api_usage_sha256": before, "cases": len(rows),
               "timing_ms_median": {key: statistics.median(values) for key, values in timings.items()},
               "timing_boundary": "Sequential warm disk caches, concurrent unrelated local experiments; not load acceptance."}
    for key, group in grouped.items():
        summary["groups"][key] = {"cases": len(group), "applied": sum(r["plan"]["applied"] for r in group),
                                  "recall@8": {m: statistics.mean(r["methods"][m]["metrics"]["recall@8"] for r in group)
                                               for m in methods},
                                  "selected_declines_vs_original": sum(r["methods"][selected_method]["metrics"]["recall@8"]
                                      < r["methods"]["original"]["metrics"]["recall@8"] for r in group),
                                  "selected_ranking_changes": sum(r["methods"][selected_method]["ranking_hash"]
                                      != r["methods"]["original"]["ranking_hash"] for r in group)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    assert summary["api_usage_unchanged"] and not summary["network_attempts"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    run(parser.parse_args())
