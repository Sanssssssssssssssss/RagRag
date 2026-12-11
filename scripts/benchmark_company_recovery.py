"""Frozen offline confirmation regression and source-only synthetic alias coverage.

The additional source aliases exclude all companies in the exposed 314 cases.
Their results are for diagnosis, never automatic correctness or real-user claims.
"""

import argparse
import hashlib
import json
import logging
import re
from collections import Counter, defaultdict
from time import perf_counter

import offline_network

offline_network.block_network()

from ragrag.archive import ArchiveRetriever, ScopeConfirmationError  # noqa: E402
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl  # noqa: E402
from ragrag.metrics import retrieval_metrics  # noqa: E402
from ragrag.report_scope import normalized_alias  # noqa: E402
from ragrag.settings import ROOT  # noqa: E402


def seeded(text):
    return hashlib.sha256(("company-recovery-source-check-v1:"+text).encode()).hexdigest()


def source_cases(archive, excluded_codes):
    groups = defaultdict(dict)
    for rid, entry in archive.alias_manifest["reports"].items():
        meta = archive.reports[rid]
        if meta["stock_code"] in excluded_codes:
            continue
        for evidence in entry.get("aliases", []):
            alias = normalized_alias(evidence["alias"])
            if not 3 <= len(alias) <= 10 or not re.fullmatch(r"[\u4e00-\u9fff]+", alias):
                continue
            if rid not in archive.scope.by_year[meta["year"]].get(alias, ()):
                continue
            group = str(len(alias)) if len(alias) < 5 else "5-10"
            key = meta["stock_code"]
            row = {"id": rid+":"+alias, "report_id": rid, "stock_code": key,
                   "year": meta["year"], "source_alias": alias, "source": evidence,
                   "source_sha256": entry["source_sha256"], "length_group": group}
            if key not in groups[group] or seeded(row["id"]) < seeded(groups[group][key]["id"]):
                groups[group][key] = row
    selected, used_codes = [], set()
    for group, requested in [("3", 120), ("4", 160), ("5-10", 120)]:
        options = sorted(groups[group].values(), key=lambda row: seeded(row["id"]))
        count = 0
        for row in options:
            if row["stock_code"] in used_codes:
                continue
            selected.append(row)
            used_codes.add(row["stock_code"])
            count += 1
            if count == requested:
                break
    return selected, edited_cases(selected)


def edited_cases(selected):
    cases = []
    for source in selected:
        alias = source["source_alias"]
        number = int(seeded(source["id"]), 16)
        position = number % len(alias)
        replacement = next(char for char in "新海东中科华" if char != alias[position])
        swap_positions = [i for i in range(len(alias)-1) if alias[i] != alias[i+1]]
        variants = {
            "deletion": alias[:position]+alias[position+1:],
            "insertion": alias[:position]+replacement+alias[position:],
            "substitution": alias[:position]+replacement+alias[position+1:],
        }
        if swap_positions:
            swap = swap_positions[number % len(swap_positions)]
            variants["transposition"] = alias[:swap]+alias[swap+1]+alias[swap]+alias[swap+2:]
        for kind, edited in variants.items():
            cases.append({**source, "id": source["id"]+":"+kind, "kind": kind,
                          "input_name": edited, "question": f"{edited}：{source['year']}年营业收入是多少？"})
    return cases


def canonical_cases(archive, excluded_codes):
    groups = defaultdict(dict)
    for rid, meta in archive.reports.items():
        alias = normalized_alias(meta["company"])
        if (meta["stock_code"] in excluded_codes or not 3 <= len(alias) <= 10
                or not re.fullmatch(r"[\u4e00-\u9fff]+", alias)):
            continue
        group = str(len(alias)) if len(alias) < 5 else "5-10"
        row = {"id": "canonical:"+rid+":"+alias, "report_id": rid, "stock_code": meta["stock_code"],
               "year": meta["year"], "source_alias": alias, "length_group": group,
               "source": {"method": "archive_member_metadata", "company": meta["company"],
                          "member": archive.members[rid].filename},
               "source_sha256": archive.alias_manifest["reports"][rid]["source_sha256"]}
        old = groups[group].get(meta["stock_code"])
        if old is None or seeded(row["id"]) < seeded(old["id"]):
            groups[group][meta["stock_code"]] = row
    selected, used_codes = [], set()
    for group, maximum in [("3", 120), ("4", 160), ("5-10", 120)]:
        count = 0
        for row in sorted(groups[group].values(), key=lambda r: seeded(r["id"])):
            if row["stock_code"] in used_codes:
                continue
            selected.append(row)
            used_codes.add(row["stock_code"])
            count += 1
            if count == maximum:
                break
    return selected, edited_cases(selected)


def alias_audit(archive):
    suspects = []
    for rid, entry in archive.alias_manifest["reports"].items():
        canonical = {normalized_alias(archive.reports[rid][field]) for field in ("company", "company_full")}
        for evidence in entry.get("aliases", []):
            alias = normalized_alias(evidence["alias"])
            if alias in canonical:
                continue
            reasons = []
            if re.search(r"报告期|(?:或|及|与|和)本公司|本公司(?:或|及|与|和)", alias):
                reasons.append("report_context_or_unsplit_self_reference")
            stem = re.sub(r"(?:股份)?(?:有限)?公司$", "", alias)
            if stem != alias and len(stem) < 3:
                reasons.append("short_stem_in_noncanonical_corporate_name")
            if reasons:
                suspects.append({"report_id": rid, "alias": alias, "reasons": reasons, "source": evidence})
    return suspects


def group_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["kind"]].append(row)
    return {kind: {
        "cases": len(items), "expected_offered": sum(r["expected_offered"] for r in items),
        "automatic_selection": sum(bool(r["auto_selected"]) for r in items),
        "wrong_automatic_selection": sum(bool(r["auto_selected"]) and r["auto_selected"] != r["expected_report"]
                                         for r in items),
        "noncollision_wrong_automatic_selection": sum(
            bool(r["auto_selected"]) and r["auto_selected"] != r["expected_report"]
            and not r.get("mutation_is_another_exact_identity", False) for r in items),
        "ambiguous_candidate_sets": sum(len(r["offered"]) > 1 for r in items),
        "over_five_candidates": sum(len(r["offered"]) > 5 for r in items),
        "max_candidate_count": max((len(r["offered"]) for r in items), default=0),
    } for kind, items in groups.items()}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    original = read_jsonl(ROOT / "runs/issue-fixes-20261021/workflows-v1/company-cases.jsonl")
    controls = {r["base_id"]: r for r in read_jsonl(
        ROOT / "runs/query-robustness-20261021/fixed-v1/results.jsonl") if r["kind"] == "baseline"}
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, candidate={"rerank": False}, edge_policy="facts")
    excluded_codes = {row["report_id"].split("-")[0] for row in original}
    selected, added = source_cases(runtime.archive, excluded_codes)
    fresh_aliases, fresh_cases = canonical_cases(
        runtime.archive, excluded_codes | {r["stock_code"] for r in selected}) if args.check_canonical else ([], [])
    write_jsonl(output / "regression-cases.jsonl", original)
    write_jsonl(output / "source-aliases.jsonl", selected)
    write_jsonl(output / "source-cases.jsonl", added)
    write_jsonl(output / "canonical-aliases.jsonl", fresh_aliases)
    write_jsonl(output / "canonical-cases.jsonl", fresh_cases)
    suspects = alias_audit(runtime.archive)
    write_jsonl(output / "alias-audit.jsonl", suspects)
    write_json(output / "commitment.json", {
        "original_cases": len(original), "original_cases_hash": fingerprint(original),
        "source_aliases": len(selected), "source_cases": len(added), "source_cases_hash": fingerprint(added),
        "excluded_company_codes": sorted(excluded_codes),
        "policy": "All single-edit candidates remain selectable; no confidence ranking or automatic choice. "
        "Two-character inputs only recover missing characters in three-character source aliases. "
        "The original source-only batch is exposed after company-v1 and is replayed in later versions. "
        "The additional canonical batch excludes its company codes; first checked in company-v2, "
        "then replayed after scope boundary fixes. "
        "All denominators retain failed cases and suspect aliases; no answer quality claim.",
        "canonical_aliases": len(fresh_aliases), "canonical_cases": len(fresh_cases),
        "canonical_cases_hash": fingerprint(fresh_cases),
        "seed": "company-recovery-source-check-v1", "api_ledger_before": before,
    })
    loads = 0
    real_load = runtime._load

    def counted_load(report_id):
        nonlocal loads
        loads += 1
        return real_load(report_id)

    runtime._load = counted_load
    results, coverage, fresh_coverage = [], [], []
    started = perf_counter()
    try:
        for number, case in enumerate(original, 1):
            previous_loads = loads
            docs = runtime.search(case["question"])
            trace = runtime.last_trace
            offered = [c["report_id"] for c in trace.get("scope", {}).get("company_candidates", [])]
            row = {"id": case["id"], "kind": case["kind"], "question": case["question"],
                   "expected_report": case["report_id"], "offered": offered,
                   "expected_offered": case["report_id"] in offered,
                   "auto_selected": trace.get("report_id", ""), "returned_documents": len(docs),
                   "loads_before_confirmation": loads-previous_loads}
            if row["expected_offered"]:
                documents = runtime.search(case["question"], confirmed_report_id=case["report_id"])
                row.update(metrics=retrieval_metrics([d.meta["page_id"] for d in documents], case["gold_pages"]),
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
            if number % 60 == 0 or number == len(original):
                print(json.dumps({"regression": number, "total": len(original)}), flush=True)
        write_jsonl(output / "regression-results.jsonl", results)
        for number, case in enumerate(added+fresh_cases, 1):
            trace = runtime.archive.scope.resolve(case["question"])
            offered = [c["report_id"] for c in trace.get("company_candidates", [])]
            exact_targets = sorted(runtime.archive.scope.by_year[case["year"]].get(case["input_name"], ()))
            destination = coverage if number <= len(added) else fresh_coverage
            destination.append({"id": case["id"], "kind": case["kind"], "question": case["question"],
                             "expected_report": case["report_id"], "source_alias": case["source_alias"],
                             "length_group": case["length_group"], "input_name": case["input_name"],
                             "offered": offered, "expected_offered": case["report_id"] in offered,
                             "auto_selected": trace["report_id"], "status": trace["status"],
                             "exact_alias_targets": exact_targets,
                             "mutation_is_another_exact_identity": bool(exact_targets)
                             and case["report_id"] not in exact_targets})
            if number % 400 == 0 or number == len(added)+len(fresh_cases):
                print(json.dumps({"source_cases": number, "total": len(added)+len(fresh_cases)}), flush=True)
        write_jsonl(output / "source-results.jsonl", coverage)
        write_jsonl(output / "canonical-results.jsonl", fresh_coverage)
    finally:
        runtime.close()
    summary = {
        "regression": group_summary(results), "source_only": group_summary(coverage),
        "canonical_additional": group_summary(fresh_coverage), "suspect_catalog_alias_rows": len(suspects),
        "regression_all": {"cases": len(results),
                           "expected_offered": sum(r["expected_offered"] for r in results),
                           "same_as_standard": sum(r.get("same_as_standard", False) for r in results),
                           "loads_before_confirmation": sum(r["loads_before_confirmation"] for r in results),
                           "invalid_choice_rejected": sum(r["invalid_choice_rejected"] for r in results),
                           "invalid_choice_loaded_source": sum(r["invalid_choice_loaded_source"] for r in results)},
        "source_all": {"cases": len(coverage), "aliases": len(selected),
                       "expected_offered": sum(r["expected_offered"] for r in coverage),
                       "correct_automatic_selection": sum(r["auto_selected"] == r["expected_report"] for r in coverage),
                       "wrong_automatic_selection": sum(bool(r["auto_selected"]) and r["auto_selected"] != r["expected_report"]
                                                        for r in coverage),
                       "noncollision_wrong_automatic_selection": sum(
                           bool(r["auto_selected"]) and r["auto_selected"] != r["expected_report"]
                           and not r["mutation_is_another_exact_identity"] for r in coverage),
                       "mutations_equal_another_exact_identity": sum(r["mutation_is_another_exact_identity"] for r in coverage),
                       "statuses": dict(Counter(r["status"] for r in coverage))},
        "seconds": perf_counter()-started, "network_attempts": offline_network.ATTEMPTS,
        "api_usage_unchanged": before == hashlib.sha256(ledger.read_bytes()).hexdigest(),
    }
    summary["canonical_all"] = {
        "aliases": len(fresh_aliases), "cases": len(fresh_coverage),
        "expected_offered": sum(r["expected_offered"] for r in fresh_coverage),
        "correct_automatic_selection": sum(r["auto_selected"] == r["expected_report"] for r in fresh_coverage),
        "wrong_automatic_selection": sum(bool(r["auto_selected"]) and r["auto_selected"] != r["expected_report"]
                                         for r in fresh_coverage),
        "noncollision_wrong_automatic_selection": sum(
            bool(r["auto_selected"]) and r["auto_selected"] != r["expected_report"]
            and not r["mutation_is_another_exact_identity"] for r in fresh_coverage),
        "mutations_equal_another_exact_identity": sum(r["mutation_is_another_exact_identity"] for r in fresh_coverage),
        "statuses": dict(Counter(r["status"] for r in fresh_coverage)),
    }
    independent_probes = ROOT / "runs/query-boundaries-20261023/fixed-v1/scope-probes.json"
    if independent_probes.exists():
        from ragrag.report_scope import ReportScope
        data = json.loads(independent_probes.read_text(encoding="utf-8"))
        resolver = ReportScope(data["reports"])
        probes = []
        for original_probe in data["rows"]:
            trace = resolver.resolve(original_probe["question"])
            probes.append({**original_probe, "trace": trace,
                           "passed": trace["report_id"] == original_probe["expected_report_id"]})
        write_json(output / "independent-scope-probes.json", {"reports": data["reports"], "rows": probes})
        summary["independent_scope_probes"] = {"cases": len(probes), "passed": sum(r["passed"] for r in probes)}
        integrated = ROOT / "runs/offline-research-20261023/regression-v1/results.jsonl"
        previous = ROOT / "runs/issue-fixes-20261021/regression-v1/results.jsonl"
        if integrated.exists() and previous.exists():
            older = {r["id"]: r for r in read_jsonl(previous)}
            restorations = []
            for row in read_jsonl(integrated):
                before_row = older[row["id"]]
                if before_row["resolved"] and not row["resolved"]:
                    trace = runtime.archive.scope.resolve(row["question"])
                    restorations.append({"id": row["id"], "question": row["question"],
                                         "expected_report": before_row["resolved"], "current_scope": trace,
                                         "restored": trace["report_id"] == before_row["resolved"]})
            write_jsonl(output / "scope-restorations.jsonl", restorations)
            summary["scope_restorations"] = {"cases": len(restorations),
                                             "restored": sum(r["restored"] for r in restorations)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    assert summary["api_usage_unchanged"] and not summary["network_attempts"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    parser.add_argument("--check-canonical", action="store_true")
    run(parser.parse_args())
