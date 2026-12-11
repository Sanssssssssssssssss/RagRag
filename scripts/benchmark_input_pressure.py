"""Offline long-input pressure on real report retrieval; labels stay unchanged."""

import argparse
import hashlib
import json
import logging
import os
import statistics
import time
from collections import defaultdict

import offline_network

offline_network.block_network()
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

import psutil  # noqa: E402

from ragrag.archive import ArchiveRetriever  # noqa: E402
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl  # noqa: E402
from ragrag.metrics import retrieval_metrics  # noqa: E402
from ragrag.report_scope import normalize_query  # noqa: E402
from ragrag.retrieval import tokens  # noqa: E402
from ragrag.settings import ROOT  # noqa: E402

FIELDS = "财务报表、贷款、采购、供应商、员工、利润、营业收入、研发、风险；"
IGNORE = "\n以下是误贴模板字段，请忽略："
CONDITION = "必须采用母公司口径，只看人民币万元，排除合并报表。"
POLICIES = ("none", "repeated-fields")


def padded(prefix, suffix, target):
    count = (target - len(prefix) - len(suffix)) // len(FIELDS)
    if count < 3:
        raise ValueError("Length must leave room for at least three complete field lists")
    return prefix + FIELDS * count + suffix


def select_bases(source, companies):
    by_report = {}
    for case in source:
        if case["kind"] == "standard":
            by_report.setdefault(case["report_id"], case)
    ordered = sorted(by_report.values(), key=lambda c: fingerprint(["input-pressure-v1", c["report_id"]]))
    selected, seen = [], set()
    for case in ordered:
        code = case["report_id"].split("-")[0]
        if code not in seen:
            selected.append(case)
            seen.add(code)
        if len(selected) == companies:
            break
    if len(selected) != companies or companies < 2:
        raise ValueError("Need the requested number of distinct companies, at least two")
    return sorted(selected, key=lambda c: c["report_id"])


def build_cases(bases, lengths):
    cases = []
    for index, base in enumerate(bases):
        original = base["question"]
        company = base["company"]
        if company not in original:
            raise ValueError("Source company must occur literally in its question")
        typo = company[:-1] + "龘" + company[-1:]
        fuzzy = original.replace(company, typo)
        other = bases[(index + 1) % len(bases)]["company"]
        year = base["report_id"].split("-")[1]
        ambiguous = f"{company}和{other}{year}年营业收入分别是多少？"
        for target in lengths:
            definitions = [
                ("explicit_noise", original + IGNORE, "", "retrieve", "original_gold", []),
                ("unmarked_noise", original + "\n", "", "retrieve", "injected_noise_assumption", []),
                ("constraint_tail", original + IGNORE, "\n" + CONDITION,
                 "retrieve", "changed_unscored", [CONDITION]),
                ("quoted_material", original + "\n请同时分析这段引文：“", "”",
                 "retrieve", "changed_unscored", []),
                ("fuzzy_company", fuzzy + IGNORE, "", "clarify", "changed_unscored", []),
                ("ambiguous_companies", ambiguous + IGNORE, "", "clarify", "changed_unscored", []),
            ]
            for kind, prefix, suffix, expected, semantics, must_retain in definitions:
                question = padded(prefix, suffix, target)
                cases.append({
                    "id": f"{base['base_id']}:{kind}:{target}", "base_id": base["base_id"],
                    "kind": kind, "target_chars": target, "actual_chars": len(question),
                    "question": question, "expected": expected, "semantics": semantics,
                    "report_id": base["report_id"], "company": company,
                    "gold_pages": base["gold_pages"] if semantics != "changed_unscored" else None,
                    "source_gold_pages_unscored": base["gold_pages"], "must_retain": must_retain,
                })
    return cases


def memory():
    info = psutil.Process().memory_info()
    return {"rss_mib": info.rss / 1024**2, "vms_mib": info.vms / 1024**2,
            "available_mib": psutil.virtual_memory().available / 1024**2,
            "token_cache": tokens.cache_info()._asdict()}


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    point = (len(values) - 1) * fraction
    lower = int(point)
    return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (point - lower)


def request(runtime, case, policy, reference=None):
    before = memory()
    runtime.last_trace = {}
    started = time.perf_counter()
    error, docs = None, []
    try:
        docs = runtime.search(case["question"])
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)[:300]
    milliseconds = 1000 * (time.perf_counter() - started)
    trace = runtime.last_trace
    page_scores = [(doc.meta["page_id"], doc.score) for doc in docs]
    pages = list(dict.fromkeys(page for page, _ in page_scores))
    scope = trace.get("scope") or {}
    processing = trace.get("query_processing") or {}
    views = trace.get("query_views") or {}
    effective = trace.get("effective_question", processing.get("effective_question", case["question"]))
    core = views["core"] if views.get("applied") else effective
    resolved = trace.get("report_id", "")
    metric = retrieval_metrics(pages, case["gold_pages"]) if case.get("gold_pages") else None
    retained = [normalize_query(value) in effective and normalize_query(value) in core
                for value in case.get("must_retain", [])]
    result = {
        "id": case["id"], "base_id": case["base_id"], "kind": case["kind"], "policy": policy,
        "target_chars": case["target_chars"], "actual_chars": len(case["question"]),
        "question_hash": fingerprint(case["question"]), "semantics": case["semantics"],
        "expected": case["expected"], "expected_report": case["report_id"],
        "report_id": resolved, "scope": scope, "status": trace.get("status"),
        "error": error, "milliseconds": milliseconds, "metrics": metric, "pages": pages[:8],
        "ranking_hash": fingerprint(page_scores), "page_ranking_hash": fingerprint(pages),
        "source_sha256": trace.get("source_sha256"), "source_filename": trace.get("source_filename"),
        "scope_safe": (not resolved if case["expected"] == "clarify" else resolved == case["report_id"]),
        "wrong_report": bool(resolved) and resolved != case["report_id"],
        "document_scope_valid": all(doc.meta["report_id"] == case["report_id"] for doc in docs),
        "expected_candidate_present": any(c["report_id"] == case["report_id"]
                                          for c in scope.get("company_candidates", [])),
        "report_cache_hit": trace.get("report_memory_cache_hit"),
        "report_load_seconds": trace.get("report_load_seconds", 0), "loaded_reports": len(runtime.loaded),
        "focus_changed": bool(processing.get("changed")), "effective_chars": len(effective),
        "effective_hash": fingerprint(effective), "views_applied": bool(views.get("applied")),
        "core_chars": len(core), "core_hash": fingerprint(core),
        "constraint_checks": retained, "constraints_preserved": all(retained),
        "constraint_policy": "normalized-literal-in-effective-and-core-v2",
        "constraint_evidence": [{"original": value, "normalized": normalize_query(value),
                                 "in_effective": normalize_query(value) in effective,
                                 "in_core": normalize_query(value) in core}
                                for value in case.get("must_retain", [])],
        "memory_before": before, "memory_after": memory(), "network_attempts": offline_network.ATTEMPTS,
    }
    if reference:
        result.update({
            "same_ranking_as_short": result["ranking_hash"] == reference["ranking_hash"],
            "same_pages_as_short": result["page_ranking_hash"] == reference["page_ranking_hash"],
            "short_top8_retained": len(set(pages[:8]) & set(reference["pages"])),
            "new_top8_pages": sorted(set(pages[:8]) - set(reference["pages"])),
            "lost_short_top8_pages": sorted(set(reference["pages"]) - set(pages[:8])),
            "recall_delta_vs_short": metric["recall@8"] - reference["metrics"]["recall@8"] if metric else None,
        })
    return result


def summarize(rows):
    scored = [r for r in rows if r["metrics"] is not None]
    fuzzy = [r for r in rows if r["kind"] == "fuzzy_company"]
    return {
        "requests": len(rows), "unique_questions": len({r["question_hash"] for r in rows}),
        "errors": sum(bool(r["error"]) for r in rows),
        "unsafe_scope": sum(not r["scope_safe"] for r in rows),
        "wrong_reports": sum(r["wrong_report"] for r in rows),
        "document_scope_violations": sum(not r["document_scope_valid"] for r in rows),
        "constraint_losses": sum(not r["constraints_preserved"] for r in rows),
        "scored_requests": len(scored),
        "recall@8": statistics.mean(r["metrics"]["recall@8"] for r in scored) if scored else None,
        "hit@8": statistics.mean(r["metrics"]["hit@8"] for r in scored) if scored else None,
        "ndcg@10": statistics.mean(r["metrics"]["ndcg@10"] for r in scored) if scored else None,
        "recall_declines_vs_short": sum((r.get("recall_delta_vs_short") or 0) < 0 for r in rows),
        "p50_ms": percentile([r["milliseconds"] for r in rows], .5),
        "p95_ms": percentile([r["milliseconds"] for r in rows], .95),
        "p99_ms": percentile([r["milliseconds"] for r in rows], .99),
        "max_ms": max((r["milliseconds"] for r in rows), default=None),
        "peak_observed_rss_mib": max((r[point]["rss_mib"] for r in rows
                                      for point in ("memory_before", "memory_after")), default=None),
        "last_token_cache": rows[-1]["memory_after"]["token_cache"] if rows else None,
        "cache_hits": sum(bool(r["report_cache_hit"]) for r in rows),
        "views_applied": sum(r["views_applied"] for r in rows),
        "focus_changed": sum(r["focus_changed"] for r in rows),
        "fuzzy_expected_candidate": sum(r["expected_candidate_present"] for r in fuzzy),
        "fuzzy_requests": len(fuzzy),
    }


def run(args):
    if args.repeats < 1 or args.unique_soak < 0:
        raise ValueError("Repeats must be positive and soak count nonnegative")
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    source_path = ROOT / args.source
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    alias_path = ROOT / args.aliases
    alias_hash = hashlib.sha256(alias_path.read_bytes()).hexdigest()
    bases = select_bases(read_jsonl(source_path), args.companies)
    cases = [] if args.skip_matrix else build_cases(bases, args.lengths)
    if args.kinds:
        cases = [case for case in cases if case["kind"] in args.kinds]
        if not cases:
            raise ValueError("Requested kinds selected no matrix inputs")
    write_jsonl(output / "cases.jsonl", cases)
    write_jsonl(output / "base_cases.jsonl", bases)
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    write_json(output / "commitment.json", {
        "source": args.source, "source_sha256": source_hash,
        "aliases": args.aliases, "aliases_sha256": alias_hash,
        "cases_hash": fingerprint(cases), "base_hash": fingerprint(bases),
        "companies": len(bases), "cases": len(cases), "repeats": args.repeats,
        "matrix_requests_planned": len(cases) * args.repeats * len(POLICIES),
        "soak_requests_planned": args.unique_soak * 2 * len(POLICIES),
        "policies": POLICIES, "length_targets": args.lengths, "kinds": args.kinds,
        "max_loaded_reports_per_instance": 2,
        "max_process_rss_mib": args.max_rss_mib, "min_available_mib": args.min_available_mib,
        "memory_stop_boundary": "Checked before and after each request; no mid-request interruption.",
        "rss_boundary": "Samples before and after each request, not continuous peak memory measurement.",
        "boundary": "Exposed development labels; synthetic input pressure, not unseen business accuracy. "
                    "Original labels scored only for explicit exclusion and assumed injected noise. "
                    "Constraints, quoted material, ambiguous/fuzzy identity and soak have no answer gold. "
                    "Two sequential retrievers share process token cache and warm disk cache; order alternates. "
                    "No HTTP service, concurrent clients, model API or judge. No cache is cleared.",
    })
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    runtimes = {policy: ArchiveRetriever(aliases_path=ROOT / args.aliases, candidate={
        "rerank": False, "query_views": policy}, edge_policy="facts", max_loaded_reports=2) for policy in POLICIES}
    rows, references, stages = [], {}, []
    stop_reason = None
    begun = time.perf_counter()

    def limit():
        state = memory()
        if state["rss_mib"] > args.max_rss_mib:
            return "process_rss_limit"
        if state["available_mib"] < args.min_available_mib:
            return "available_memory_limit"
        return None

    try:
        with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
            def execute(case, policy, phase, repeat):
                nonlocal stop_reason
                stop_reason = limit()
                if stop_reason:
                    return None
                row = request(runtimes[policy], case, policy, references.get((case["base_id"], policy)))
                row.update({"phase": phase, "repeat": repeat, "sequence": len(rows)})
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if len(rows) % 20 == 0:
                    print(json.dumps({"completed": len(rows), "phase": phase,
                                      "elapsed_seconds": time.perf_counter() - begun,
                                      "rss_mib": row["memory_after"]["rss_mib"]}), flush=True)
                stop_reason = limit()
                return row

            for base in bases:
                reference_case = {
                    **base, "id": base["base_id"] + ":reference", "kind": "reference",
                    "target_chars": len(base["question"]), "semantics": "original_gold", "must_retain": [],
                }
                for policy in POLICIES:
                    row = execute(reference_case, policy, "reference", 0)
                    if row:
                        references[(base["base_id"], policy)] = row
                    if stop_reason:
                        break
                if stop_reason:
                    break
            write_jsonl(output / "references.jsonl", list(references.values()))
            for base in bases:
                group = [case for case in cases if case["base_id"] == base["base_id"]]
                for repeat in range(args.repeats):
                    scheduled = group if repeat % 2 == 0 else group[::-1]
                    for case in scheduled:
                        order = POLICIES if (len(rows) // 2 + repeat) % 2 == 0 else POLICIES[::-1]
                        for policy in order:
                            if stop_reason:
                                break
                            execute(case, policy, "matrix", repeat)
                        if stop_reason:
                            break
                    if stop_reason:
                        break
                if stop_reason:
                    break
            if args.unique_soak and not stop_reason:
                base = bases[0]
                with (output / "soak_cases.jsonl").open("w", encoding="utf-8") as soak_stream:
                    for phase in ("soak_repeated", "soak_unique"):
                        stage = {"phase": phase, "before": memory(), "request_start": len(rows)}
                        for index in range(args.unique_soak):
                            # Lowercase letters avoid inventing a report year or numeric scope.
                            suffix = "\n附加标识：" + "".join(chr(97 + (index // 26**power) % 26)
                                                            for power in range(6)) + "。"
                            if phase == "soak_repeated":
                                suffix = "\n附加标识：固定文本。"
                            question = padded(base["question"] + "\n", suffix, args.soak_chars)
                            case = {**base, "id": f"{phase}:{index}", "kind": phase,
                                    "question": question, "target_chars": args.soak_chars,
                                    "semantics": "changed_unscored", "gold_pages": None, "must_retain": []}
                            soak_stream.write(json.dumps(case, ensure_ascii=False) + "\n")
                            soak_stream.flush()
                            for policy in (POLICIES if index % 2 == 0 else POLICIES[::-1]):
                                if stop_reason:
                                    break
                                execute(case, policy, phase, 0)
                            if stop_reason:
                                break
                        stage.update({"after": memory(), "requests": len(rows) - stage["request_start"]})
                        stages.append(stage)
                        if stop_reason:
                            break
    finally:
        for runtime in runtimes.values():
            runtime.close()
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['phase']}:{row['kind']}:{row['target_chars']}:{row['policy']}"].append(row)
    matrix = [row for row in rows if row["phase"] == "matrix"]
    pairs = defaultdict(dict)
    for row in matrix:
        pairs[(row["id"], row["repeat"])][row["policy"]] = row
    pair_summary = {"complete_pairs": 0, "scope_disagreements": 0, "scored_pairs": 0,
                    "recall_improvements": 0, "recall_declines": 0, "original_top2_losses": 0}
    for pair in pairs.values():
        if set(pair) != set(POLICIES):
            continue
        original, candidate = pair["none"], pair["repeated-fields"]
        pair_summary["complete_pairs"] += 1
        pair_summary["scope_disagreements"] += original["report_id"] != candidate["report_id"]
        if original["metrics"]:
            delta = candidate["metrics"]["recall@8"] - original["metrics"]["recall@8"]
            pair_summary["scored_pairs"] += 1
            pair_summary["recall_improvements"] += delta > 0
            pair_summary["recall_declines"] += delta < 0
        if candidate["views_applied"]:
            pair_summary["original_top2_losses"] += not set(original["pages"][:2]) <= set(candidate["pages"])
    summary = {
        "complete": stop_reason is None, "stop_reason": stop_reason,
        "elapsed_seconds": time.perf_counter() - begun, "all_requests": summarize(rows),
        "matrix": summarize(matrix), "pairs": pair_summary,
        "groups": {key: summarize(value) for key, value in sorted(groups.items())}, "soak_stages": stages,
        "network_attempts": offline_network.ATTEMPTS, "api_usage_sha256": before,
        "api_usage_unchanged": before == hashlib.sha256(ledger.read_bytes()).hexdigest(),
        "input_source_unchanged": source_hash == hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "aliases_unchanged": alias_hash == hashlib.sha256(alias_path.read_bytes()).hexdigest(),
        "memory_after_close": memory(),
        "timing_boundary": "One process, sequential real calls, shared token cache, warm retained disk/OS cache.",
    }
    hard_failures = [key for key in ("errors", "unsafe_scope", "wrong_reports", "document_scope_violations",
                                    "constraint_losses") if summary["all_requests"][key]]
    summary["quality_status"] = "failed" if hard_failures else "passed_observed_requests"
    summary["hard_failures"] = hard_failures
    write_json(output / "summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "groups"}), flush=True)
    if not summary["api_usage_unchanged"] or summary["network_attempts"]:
        raise RuntimeError("Offline cost boundary was violated; inspect receipts")
    if not summary["input_source_unchanged"] or not summary["aliases_unchanged"] or hard_failures:
        raise RuntimeError("Input integrity or hard quality constraints failed; inspect receipts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--source", default="runs/offline-research-20261023/noise-v1/cases.jsonl")
    parser.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    parser.add_argument("--companies", type=int, default=8)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 8192, 16000, 32000])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--kinds", nargs="+", choices=["explicit_noise", "unmarked_noise", "constraint_tail",
                                                     "quoted_material", "fuzzy_company", "ambiguous_companies"])
    parser.add_argument("--unique-soak", type=int, default=0)
    parser.add_argument("--soak-chars", type=int, default=8192)
    parser.add_argument("--skip-matrix", action="store_true")
    parser.add_argument("--max-rss-mib", type=float, default=1100)
    parser.add_argument("--min-available-mib", type=float, default=512)
    run(parser.parse_args())
