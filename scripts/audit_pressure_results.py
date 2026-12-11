"""Read-only, standard-library audit of saved offline pressure experiments.

No retrieval/model imports or network operations. All discrepancies survive in the
receipt; an incomplete run is not silently excluded from the audit denominator.
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def score(pages, gold):
    gold = set(gold or [])
    if not gold:
        return None
    hits = len(set(list(dict.fromkeys(pages))[:8]) & gold)
    return {"recall@8": hits / len(gold), "hit@8": float(hits > 0)}


def percentile(values):
    values = sorted(values)
    result = {"samples": len(values)}
    if values:
        for p in (50, 95, 99):
            position = (len(values) - 1) * p / 100
            lower = int(position)
            result[f"p{p}"] = values[lower] + (values[min(lower + 1, len(values) - 1)]
                                              - values[lower]) * (position - lower)
    return result


class Audit:
    def __init__(self, workspace):
        self.workspace = workspace
        self.issues = []
        self.limitations = []
        self.checks = 0

    def issue(self, location, message, **details):
        self.issues.append({"location": str(location), "message": message, **details})

    def equal(self, location, actual, expected):
        self.checks += 1
        if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
            valid = math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10)
        else:
            valid = actual == expected
        if not valid:
            self.issue(location, "Value mismatch", actual=actual, expected=expected)

    def fields(self, location, actual, expected, required=True):
        for key, value in expected.items():
            if key in actual:
                self.equal(f"{location}/{key}", actual[key], value)
            elif required:
                self.issue(f"{location}/{key}", "Required field missing", expected=value)

    def read(self, path, lines=False, optional=False):
        if optional and not path.exists():
            return [] if lines else {}
        try:
            if not lines:
                return json.loads(path.read_text(encoding="utf-8"))
            rows = []
            for number, text in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if text.strip():
                    try:
                        rows.append(json.loads(text))
                    except (ValueError, TypeError) as exc:
                        self.issue(path, "Invalid JSONL record", line=number, error=str(exc))
            return rows
        except (OSError, ValueError, TypeError) as exc:
            self.issue(path, "Cannot read evidence", error=str(exc))
            return [] if lines else {}

    def hash_equal(self, path, expected):
        try:
            actual = file_hash(path)
            self.equal(path, actual, expected)
            return actual
        except OSError as exc:
            self.issue(path, "Cannot hash evidence", error=str(exc))
            return None


def audit_runtime(audit, path):
    manifest = audit.read(path / "runtime.json")
    declared = manifest.get("source_files", {})
    actual = {p.relative_to(path).as_posix() for folder in ("src", "scripts")
              for p in (path / folder).rglob("*.py")}
    audit.equal(path / "inventory", sorted(actual), sorted(declared))
    for relative, expected in declared.items():
        source = (path / relative).resolve()
        if not source.is_relative_to(path.resolve()):
            audit.issue(path, "Source entry escapes runtime", entry=relative)
            continue
        audit.hash_equal(source, expected)
    source_hash = hashlib.sha256(json.dumps(declared, sort_keys=True).encode()).hexdigest()
    audit.equal(path / "source_hash", manifest.get("source_hash"), source_hash)
    if manifest.get("source_runtime"):
        prior_path = (audit.workspace / manifest["source_runtime"]).resolve()
        prior = audit.read(prior_path / "runtime.json")
        audit.equal(path / "source_runtime_hash", source_hash, prior.get("source_hash"))
        audit.equal(path / "source_runtime_files", declared, prior.get("source_files"))
    arguments = manifest.get("arguments", [])
    output = None
    if "--output" in arguments and arguments.index("--output") + 1 < len(arguments):
        output = str((audit.workspace / arguments[arguments.index("--output") + 1]).resolve())
    return {"runtime": str(path), "files": len(declared), "source_hash": source_hash,
            "entrypoint": manifest.get("entrypoint"), "output": output,
            "source_runtime": manifest.get("source_runtime")}


def inventory(audit, location, observed, expected):
    observed_counts, expected_counts = Counter(observed), Counter(expected)
    missing = list((expected_counts - observed_counts).elements())
    unexpected = list((observed_counts - expected_counts).elements())
    audit.equal(f"{location}/count", len(observed), len(expected))
    if missing or unexpected:
        audit.issue(location, "Inventory mismatch", missing=missing, unexpected_or_duplicate=unexpected)
    return not missing and not unexpected


def audit_scenario(audit, folder, config, schedule_hash, reference, legacy):
    start = len(audit.issues)
    summary = audit.read(folder / "summary.json")
    schedule = audit.read(folder / "schedule.jsonl", lines=True)
    rows = audit.read(folder / "requests.jsonl", lines=True)
    planned = config["requests"] if config["mode"] == "closed" else round(config["rate"] * config["duration"])
    audit.equal(folder / "schedule_hash", fingerprint(schedule), schedule_hash)
    inventory(audit, folder / "schedule_indices", [r.get("index") for r in schedule], range(planned))
    valid = inventory(audit, folder / "request_indices", [r.get("index") for r in rows], range(planned))
    by_index = {r["index"]: r for r in schedule if "index" in r}
    outcomes = Counter(r.get("outcome", "missing") for r in rows)
    completed, retrieval, clarify = [], [], []
    seen_indices = set()
    missing_ranking_evidence = 0
    for row in rows:
        index = row.get("index")
        case = by_index.get(index)
        location = f"{folder}/request[{index}]"
        if case is None:
            continue
        ref = reference.get(case["id"])
        if ref is None:
            audit.issue(location, "Scheduled case missing from committed reference", case_id=case["id"])
        else:
            audit.equal(location + "/scheduled_reference", {k: v for k, v in case.items() if k != "index"}, ref)
        audit.fields(location, row, {"case_id": case["id"], "kind": case["kind"], "expected": case["expected"]})
        reference_metric = score(case.get("pages", []), case["gold_pages"])
        audit.fields(location + "/reference_metrics", case["metrics"], reference_metric)
        if "reference_recall@8" in row:
            audit.equal(location + "/reference_recall@8", row["reference_recall@8"], reference_metric["recall@8"])
        if "reference_hit@8" in row:
            audit.equal(location + "/reference_hit@8", row["reference_hit@8"], reference_metric["hit@8"])
        item = {"kind": case["kind"], "recall": 0.0, "hit": 0.0,
                "reference_recall": reference_metric["recall@8"],
                "reference_hit": reference_metric["hit@8"], "delivered": False,
                "completed": row.get("outcome") == "completed", "row": row}
        if index not in seen_indices:
            if case["expected"] == "retrieve":
                retrieval.append(item)
            else:
                clarify.append(item)
        seen_indices.add(index)
        if row.get("outcome") != "completed":
            continue
        completed.append(row)
        actual = score(row.get("pages", []), case["gold_pages"])
        audit.fields(location, row, actual)
        item.update(recall=actual["recall@8"], hit=actual["hit@8"])
        resolved = row.get("resolved", "")
        wrong = bool(resolved) and resolved != case["report_id"]
        wrong = wrong or any(str(page).split(":")[0] != case["report_id"] for page in row.get("pages", []))
        same_scope = resolved == case.get("resolved", "")
        audit.equal(location + "/wrong_report", row.get("wrong_report"), wrong)
        audit.equal(location + "/scope_matches_reference", row.get("scope_matches_reference"), same_scope)
        if row.get("ranking_hash") is not None:
            audit.equal(location + "/ranking_matches_reference", row.get("ranking_matches_reference"),
                        row["ranking_hash"] == case["ranking_hash"])
            if "page_scores" in row:
                audit.equal(location + "/ranking_hash", row["ranking_hash"], fingerprint(row["page_scores"]))
                audit.equal(location + "/pages", row["pages"], [pair[0] for pair in row["page_scores"]][:8])
            else:
                missing_ranking_evidence += 1
        else:
            missing_ranking_evidence += 1
        deadline = row["observed_at"] - row["scheduled_at"] <= config["deadline"]
        audit.equal(location + "/within_deadline", row["within_deadline"], deadline)
        correct_clarification = not resolved and not row.get("pages") and row.get("status") == "explicit_company_and_year_required"
        if not legacy or "correct_clarification" in row:
            audit.equal(location + "/correct_clarification", row.get("correct_clarification"), correct_clarification)
        item["delivered"] = not row.get("error") and deadline and not wrong and same_scope
        item["correct_clarification"] = correct_clarification
    # A missing saved request still belongs in the planned arrival denominator.
    for index, case in by_index.items():
        if index not in seen_indices:
            reference_metric = score(case.get("pages", []), case["gold_pages"])
            item = {"kind": case["kind"], "recall": 0.0, "hit": 0.0,
                    "reference_recall": reference_metric["recall@8"],
                    "reference_hit": reference_metric["hit@8"], "delivered": False, "completed": False,
                    "row": {}, "correct_clarification": False}
            (retrieval if case["expected"] == "retrieve" else clarify).append(item)
    if missing_ranking_evidence:
        audit.limitations.append({"location": str(folder), "message": "Full ranking hash cannot be independently recomputed",
                                  "requests": missing_ranking_evidence, "legacy": legacy})
    actual = [item for item in retrieval if item["completed"]]
    metrics = {
        "offered": len(rows), "outcomes": dict(outcomes), "planned_requests": planned,
        "inventory_valid": valid, "completed_late": sum(not r["within_deadline"] for r in completed),
        "errors": sum(bool(r.get("error")) for r in rows),
        "wrong_reports": sum(bool(r.get("wrong_report")) for r in completed),
        "ranking_mismatches": sum(not r.get("ranking_matches_reference", False) for r in completed),
        "scope_mismatches": sum(not r.get("scope_matches_reference", False) for r in completed),
        "recall_declines": sum(item["recall"] < item["reference_recall"] for item in actual),
        "completed_retrieval_cases": len(actual), "offered_retrieval_cases": len(retrieval),
        "completed_recall@8": mean(item["recall"] for item in actual),
        "completed_hit@8": mean(item["hit"] for item in actual),
        "completed_reference_recall@8": mean(item["reference_recall"] for item in actual),
        "offered_reference_recall@8": mean(item["reference_recall"] for item in retrieval),
        "offered_reference_hit@8": mean(item["reference_hit"] for item in retrieval),
        "delivered_recall@8": mean(item["recall"] if item["delivered"] else 0 for item in retrieval),
        "delivered_hit@8": mean(item["hit"] if item["delivered"] else 0 for item in retrieval),
        "offered_clarify_cases": len(clarify),
        "delivered_correct_clarification_rate": mean(float(item["delivered"] and item.get("correct_clarification", False))
                                                     for item in clarify),
        "memory_cache_hits": sum(r.get("cache_hit") is True for r in completed),
        "memory_cache_lookups": sum(r.get("cache_hit") is not None for r in completed),
    }
    audit.fields(folder / "summary", summary, metrics, required=not legacy)
    quality_by_kind = {}
    for kind in sorted({r["kind"] for r in rows}):
        offered_kind = [item for item in retrieval if item["kind"] == kind]
        completed_kind = [item for item in offered_kind if item["completed"]]
        quality_by_kind[kind] = {
            "offered": sum(r["kind"] == kind for r in rows),
            "offered_retrieval_cases": len(offered_kind), "completed_retrieval_cases": len(completed_kind),
            "completed_recall@8": mean(item["recall"] for item in completed_kind),
            "offered_reference_recall@8": mean(item["reference_recall"] for item in offered_kind),
            "delivered_recall@8": mean(item["recall"] if item["delivered"] else 0 for item in offered_kind),
        }
        if not legacy:
            audit.fields(f"{folder}/quality_by_kind/{kind}", summary.get("quality_by_kind", {}).get(kind, {}), quality_by_kind[kind])
    times = {
        "service_seconds": [r["service_seconds"] for r in completed if r.get("service_seconds") is not None],
        "queue_seconds": [r["submitted_at"] - r["offered_at"] for r in completed],
        "dispatch_to_worker_seconds": [r["started_at"] - r["submitted_at"] for r in completed if r.get("started_at") is not None],
        "scheduled_to_worker_seconds": [r["started_at"] - r["scheduled_at"] for r in completed if r.get("started_at") is not None],
        "end_to_end_seconds": [r["observed_at"] - r["scheduled_at"] for r in completed],
        "generator_lateness_seconds": [r["offered_at"] - r["scheduled_at"] for r in rows],
    }
    if legacy:
        times["queue_seconds"] = [r["started_at"] - r["scheduled_at"] for r in completed]
        audit.limitations.append({"location": str(folder), "message": "Legacy smoke queue_seconds includes scheduled-to-worker dispatch time; no correct_clarification field was recorded. Recomputed clarification uses empty scope/pages and the explicit clarification status."})
    for name, values in times.items():
        if name in summary:
            audit.fields(f"{folder}/{name}", summary[name], percentile(values))
    elapsed = summary.get("measurement_and_drain_seconds")
    if elapsed:
        audit.equal(folder / "completion_qps_including_drain", summary.get("completion_qps_including_drain"), len(completed) / elapsed)
    network = max([r.get("network_attempts", 0) for r in rows] + [0])
    audit.equal(folder / "network_attempts", network, 0)
    warmups = audit.read(folder / "warmups.json")
    audit.equal(folder / "warmup_workers", len(warmups), config["workers"])
    audit.equal(folder / "warmup_network_attempts", max([r.get("network_attempts", 0) for r in warmups] + [0]), 0)
    audit.equal(folder / "sum_outcomes", sum(outcomes.values()), planned)
    consistent = len(audit.issues) == start
    complete = summary.get("status") == "complete" and not outcomes.get("resource_stop")
    if not complete:
        audit.issue(folder, "Scenario is not complete and passing", reported_status=summary.get("status"),
                    resource_stop_canceled=outcomes.get("resource_stop", 0))
    return {"scenario": config["name"], "legacy": legacy, "consistent": consistent, "complete": complete,
            "reported_status": summary.get("status"), "recomputed": metrics,
            "quality_by_kind": quality_by_kind, "network_attempts": network,
            "call_accounting": {"planned_requests": planned, "recorded_requests": len(rows),
                                "completed_records": len(completed),
                                "measured_retrieval_invocations": sum(r.get("service_seconds") is not None for r in completed),
                                "resource_stop_canceled": outcomes.get("resource_stop", 0),
                                "excluded_warmup_invocations": len(warmups)}}


def audit_pressure(audit, folder, commitment, ledger):
    summary = audit.read(folder / "summary.json")
    reference_path = audit.workspace / commitment["reference"]
    audit.hash_equal(reference_path, commitment["reference_sha256"])
    reference_rows = audit.read(reference_path, lines=True)
    reference = {row["id"]: row for row in reference_rows}
    # Repeated IDs in the baseline must represent identical reference records.
    for row in reference_rows:
        audit.equal(reference_path / row["id"], row, reference[row["id"]])
    audit.equal(folder / "ledger_before", commitment["api_usage_before"], ledger)
    audit.equal(folder / "ledger_after", summary.get("api_usage_sha256"), ledger)
    audit.fields(folder / "summary", summary, {"api_usage_unchanged": True, "reference_unchanged": True})
    planned = commitment["plan"]
    runs = []
    for index, config in enumerate(planned):
        case_folder = folder / config["name"]
        if not case_folder.exists():
            planned_requests = config["requests"] if config["mode"] == "closed" else round(config["rate"] * config["duration"])
            audit.issue(case_folder, "Planned scenario not executed", planned_requests=planned_requests)
            runs.append({"scenario": config["name"], "reported_status": "not_executed", "consistent": False,
                         "recomputed": {"offered": 0, "planned_requests": planned_requests}})
            continue
        case_summary = audit.read(case_folder / "summary.json", optional=True)
        legacy = bool(case_summary) and "planned_requests" not in case_summary
        try:
            runs.append(audit_scenario(audit, case_folder, config, commitment["schedule_hashes"][index], reference, legacy))
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError) as exc:
            audit.issue(case_folder, "Scenario audit could not complete", error=f"{type(exc).__name__}: {exc}")
    offered = sum(run["recomputed"]["offered"] for run in runs)
    planned_requests = sum(c["requests"] if c["mode"] == "closed" else round(c["rate"] * c["duration"]) for c in planned)
    audit.fields(folder / "aggregate", summary, {"planned_runs": len(planned), "planned_requests": planned_requests,
                                                "offered_requests": offered})
    audit.equal(folder / "summary_runs_count", len(summary.get("runs", [])), len(planned))
    for config, declared in zip(planned, summary.get("runs", [])):
        stored = audit.read(folder / config["name"] / "summary.json")
        audit.equal(folder / (config["name"] + "/aggregate_copy"), declared, stored)
    return {"type": "process_pressure", "folder": str(folder), "scenarios": runs,
            "scenario_status_counts": dict(Counter(run.get("reported_status", "unavailable") for run in runs))}


def input_stats(rows, metrics):
    scored = [row for row in rows if metrics.get(row["sequence"]) is not None]
    return {
        "requests": len(rows), "unique_questions": len({r["question_hash"] for r in rows}),
        "errors": sum(bool(r["error"]) for r in rows), "unsafe_scope": sum(not r["scope_safe"] for r in rows),
        "wrong_reports": sum(r["wrong_report"] for r in rows),
        "constraint_losses": sum(not r["constraints_preserved"] for r in rows), "scored_requests": len(scored),
        "recall@8": mean(metrics[row["sequence"]]["recall@8"] for row in scored),
        "hit@8": mean(metrics[row["sequence"]]["hit@8"] for row in scored),
        "cache_hits": sum(bool(r["report_cache_hit"]) for r in rows),
        "views_applied": sum(r["views_applied"] for r in rows),
        "focus_changed": sum(r["focus_changed"] for r in rows),
        "fuzzy_requests": sum(r["kind"] == "fuzzy_company" for r in rows),
        "fuzzy_expected_candidate": sum(r["expected_candidate_present"] for r in rows if r["kind"] == "fuzzy_company"),
    }


def audit_input(audit, folder, commitment, ledger):
    summary = audit.read(folder / "summary.json")
    cases = audit.read(folder / "cases.jsonl", lines=True)
    bases = audit.read(folder / "base_cases.jsonl", lines=True)
    soak = audit.read(folder / "soak_cases.jsonl", lines=True, optional=True)
    rows = audit.read(folder / "results.jsonl", lines=True)
    references = audit.read(folder / "references.jsonl", lines=True)
    audit.hash_equal(audit.workspace / commitment["source"], commitment["source_sha256"])
    audit.equal(folder / "cases_hash", fingerprint(cases), commitment["cases_hash"])
    audit.equal(folder / "base_hash", fingerprint(bases), commitment["base_hash"])
    audit.equal(folder / "ledger", summary.get("api_usage_sha256"), ledger)
    audit.fields(folder / "summary", summary, {"api_usage_unchanged": True, "network_attempts": 0})
    policies, repeats = commitment["policies"], commitment["repeats"]
    planned_keys = [("reference", base["base_id"] + ":reference", policy, 0) for base in bases for policy in policies]
    planned_keys += [("matrix", case["id"], policy, repeat) for case in cases for policy in policies for repeat in range(repeats)]
    planned_keys += [(case["kind"], case["id"], policy, 0) for case in soak for policy in policies]
    observed = [(row["phase"], row["id"], row["policy"], row["repeat"]) for row in rows]
    valid = inventory(audit, folder / "request_identity", observed, planned_keys)
    inventory(audit, folder / "sequences", [r["sequence"] for r in rows], range(len(rows)))
    planned_count = len(bases) * len(policies) + commitment["matrix_requests_planned"] + commitment["soak_requests_planned"]
    audit.equal(folder / "planned_total", len(rows), planned_count)
    audit.equal(folder / "soak_case_inventory", len(soak) * len(policies), commitment["soak_requests_planned"])
    audit.equal(folder / "references_copy", references, [row for row in rows if row["phase"] == "reference"])
    all_cases = {case["id"]: case for case in cases + soak}
    for base in bases:
        all_cases[base["base_id"] + ":reference"] = {**base, "id": base["base_id"] + ":reference"}
    metrics = {}
    by_kind = defaultdict(list)
    for row in rows:
        location = f"{folder}/sequence[{row['sequence']}]"
        case = all_cases[row["id"]]
        audit.equal(location + "/question_hash", row["question_hash"], fingerprint(case["question"]))
        audit.equal(location + "/actual_chars", row["actual_chars"], len(case["question"]))
        actual = score(row["pages"], case.get("gold_pages"))
        metrics[row["sequence"]] = actual
        if actual is None:
            audit.equal(location + "/metrics", row["metrics"], None)
        else:
            audit.fields(location + "/metrics", row["metrics"] or {}, actual)
        resolved = row.get("report_id", "")
        audit.equal(location + "/scope_safe", row["scope_safe"], not resolved if row["expected"] == "clarify" else resolved == case["report_id"])
        audit.equal(location + "/wrong_report", row["wrong_report"], bool(resolved) and resolved != case["report_id"])
        audit.equal(location + "/network_attempts", row.get("network_attempts"), 0)
        if row["phase"] == "matrix":
            by_kind[f"{row['kind']}:{row['policy']}:{row['target_chars']}"].append(row)
    audit.fields(folder / "all_requests", summary.get("all_requests", {}), input_stats(rows, metrics))
    matrix = [row for row in rows if row["phase"] == "matrix"]
    audit.fields(folder / "matrix", summary.get("matrix", {}), input_stats(matrix, metrics))
    groups = defaultdict(list)
    for row in rows:
        groups[f"{row['phase']}:{row['kind']}:{row['target_chars']}:{row['policy']}"].append(row)
    audit.equal(folder / "group_names", sorted(summary.get("groups", {})), sorted(groups))
    for key, values in groups.items():
        audit.fields(f"{folder}/groups/{key}", summary.get("groups", {}).get(key, {}), input_stats(values, metrics))
    if not summary.get("complete"):
        audit.issue(folder, "Input experiment incomplete", stop_reason=summary.get("stop_reason"))
    audit.limitations.append({"location": str(folder), "message": "Input rows retain only eight pages and no score list; Recall@8 and Hit@8 independently recomputed, full ranking hash and nDCG@10 not recomputable. Constraint flag aggregation is checked, semantic validity is outside this audit."})
    return {"type": "input_pressure", "folder": str(folder), "inventory_valid": valid,
            "planned_requests": planned_count, "observed_requests": len(rows),
            "all_requests": input_stats(rows, metrics), "matrix": input_stats(matrix, metrics),
            "quality_by_kind_policy_length": {key: input_stats(values, metrics) for key, values in sorted(by_kind.items())}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--experiment", action="append", help="Audit only this direct child experiment; repeat to select several")
    parser.add_argument("--workspace", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args()
    workspace = Path(args.workspace).resolve()
    root, output = (workspace / args.root).resolve(), (workspace / args.output).resolve()
    if output.exists():
        raise FileExistsError("Audit output must be a new file; prior evidence is never replaced")
    audit = Audit(workspace)
    ledger_path = workspace / "runs/api-usage.jsonl"
    try:
        ledger = file_hash(ledger_path)
    except OSError as exc:
        ledger = None
        audit.issue(ledger_path, "Cannot read API ledger", error=str(exc))
    runtimes = [audit_runtime(audit, path.parent) for path in sorted(root.glob("*/runtime.json"))]
    outputs = defaultdict(list)
    for runtime in runtimes:
        outputs[runtime["output"]].append(runtime["runtime"])
    experiments = []
    selected = set(args.experiment or [])
    found = set()
    for path in sorted(root.glob("*/commitment.json")):
        if selected and path.parent.name not in selected:
            continue
        found.add(path.parent.name)
        folder, commitment = path.parent, audit.read(path)
        audit.equal(folder / "runtime_count", len(outputs[str(folder.resolve())]), 1)
        try:
            if "plan" in commitment:
                experiments.append(audit_pressure(audit, folder, commitment, ledger))
            elif "matrix_requests_planned" in commitment:
                experiments.append(audit_input(audit, folder, commitment, ledger))
            else:
                audit.issue(path, "Unrecognized experiment schema")
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError) as exc:
            audit.issue(folder, "Experiment audit could not complete", error=f"{type(exc).__name__}: {exc}")
    if not experiments:
        audit.issue(root, "No auditable experiments found")
    if selected - found:
        audit.issue(root, "Selected experiments missing", missing=sorted(selected - found))
    audit.hash_equal(ledger_path, ledger)
    receipt = {"created_utc": datetime.now(timezone.utc).isoformat(), "root": str(root),
               "audit_script_sha256": file_hash(Path(__file__)), "standard_library_only": True,
               "selected_experiments": sorted(selected) if selected else "all",
               "status": "passed" if not audit.issues else "issues_found", "checks": audit.checks,
               "api_usage_sha256": ledger, "runtimes": runtimes, "experiments": experiments,
               "issues": audit.issues, "limitations": audit.limitations,
               "boundary": "Read-only artifact consistency audit. No retrieval, model calls, network, label correction, or independent business accuracy judgment. Completed Recall is conditional on completion; delivered Recall includes rejected/expired/late requests as zero. Missing scheduled requests are explicit audit failures."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), "status": receipt["status"], "checks": audit.checks,
                      "issues": len(audit.issues), "experiments": len(experiments)}, ensure_ascii=False))
    raise SystemExit(0 if not audit.issues else 1)


if __name__ == "__main__":
    main()
