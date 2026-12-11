"""Offline process load test with scheduled arrivals and explicit delivery accounting.

This is a local queue/retriever harness, not an HTTP server benchmark. Workers
own sequential retrievers. Original labels and prior per-query rankings are fixed.
"""

import argparse
import atexit
import hashlib
import json
import logging
import os
import random
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import offline_network

offline_network.block_network()
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

_runtime = None


def initialize(workspace, aliases, capacity):
    global _runtime
    offline_network.block_network()
    import ragrag.settings

    ragrag.settings.ROOT = Path(workspace)
    from ragrag.archive import ArchiveRetriever

    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    _runtime = ArchiveRetriever(aliases_path=Path(workspace) / aliases,
                                candidate={"rerank": False}, edge_policy="facts",
                                max_loaded_reports=capacity)
    atexit.register(_runtime.close)


def request(case, scheduled_at=None, deadline=None):
    entered = time.perf_counter()
    if scheduled_at is not None and entered-scheduled_at >= deadline:
        return {"pid": os.getpid(), "outcome": "expired_before_execution",
                "started_at": entered, "finished_at": entered,
                "network_attempts": offline_network.ATTEMPTS}
    import psutil

    from ragrag.artifacts import fingerprint
    from ragrag.metrics import retrieval_metrics
    from ragrag.retrieval import tokens

    started = time.perf_counter()
    _runtime.last_trace = {}
    docs, error = [], None
    try:
        docs = _runtime.search(case["question"])
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)[:250]
    finished = time.perf_counter()
    trace = _runtime.last_trace
    pages = [d.meta["page_id"] for d in docs]
    ranking = fingerprint([(d.meta["page_id"], d.score) for d in docs])
    resolved = trace.get("report_id", "")
    return {"pid": os.getpid(), "error": error, "started_at": started, "finished_at": finished,
            "service_seconds": finished-started, "status": trace.get("status"),
            "resolved": resolved, "pages": pages[:8], "ranking_hash": ranking,
            "page_scores": [(d.meta["page_id"], d.score) for d in docs],
            "wrong_report": (bool(resolved) and resolved != case["report_id"])
                            or any(d.meta["report_id"] != case["report_id"] for d in docs),
            "correct_clarification": not resolved and not docs
                                     and trace.get("status") == "explicit_company_and_year_required",
            "scope_matches_reference": resolved == case["resolved"],
            "ranking_matches_reference": ranking == case["ranking_hash"],
            "recall@8": retrieval_metrics(pages, case["gold_pages"])["recall@8"],
            "hit@8": retrieval_metrics(pages, case["gold_pages"])["hit@8"],
            "reference_recall@8": case["metrics"]["recall@8"],
            "reference_hit@8": case["metrics"]["hit@8"],
            "loaded_reports": len(_runtime.loaded), "cache_hit": trace.get("report_memory_cache_hit"),
            "report_load_seconds": trace.get("report_load_seconds"),
            "rss_mib": psutil.Process().memory_info().rss / 1024**2,
            "token_cache": tokens.cache_info()._asdict(), "network_attempts": offline_network.ATTEMPTS}


def percentile(values):
    import numpy as np

    return {"samples": len(values), **{f"p{p}": float(np.percentile(values, p))
                                      for p in (50, 95, 99)}} if values else {"samples": 0}


def summarize(rows, config, startup, elapsed, peak_rss, min_available, stopped):
    completed = [r for r in rows if r["outcome"] == "completed"]
    retrieval = [r for r in rows if r["expected"] == "retrieve"]
    actual = [r for r in completed if r["expected"] == "retrieve"]
    clarify = [r for r in rows if r["expected"] == "clarify"]
    def mean(items):
        return sum(items)/len(items) if items else None
    def delivered(row):
        return (row["outcome"] == "completed" and not row["error"] and row["within_deadline"]
                and not row["wrong_report"] and row["scope_matches_reference"])
    violations = {
        "errors": sum(bool(r.get("error")) for r in rows),
        "wrong_reports": sum(r["wrong_report"] for r in completed),
        "ranking_mismatches": sum(not r["ranking_matches_reference"] for r in completed),
        "scope_mismatches": sum(not r["scope_matches_reference"] for r in completed),
        "recall_declines": sum(r["recall@8"] < r["reference_recall@8"] for r in actual),
        "incorrect_clarifications": sum(not r["correct_clarification"] for r in completed
                                        if r["expected"] == "clarify"),
    }
    planned = config["requests"] if config["mode"] == "closed" else round(config["rate"]*config["duration"])
    inventory_valid = len(rows) == planned and len({r["index"] for r in rows}) == planned
    quality_by_kind = {}
    for kind in sorted({r["kind"] for r in rows}):
        offered_kind = [r for r in retrieval if r["kind"] == kind]
        complete_kind = [r for r in actual if r["kind"] == kind]
        quality_by_kind[kind] = {
            "offered": sum(r["kind"] == kind for r in rows),
            "offered_retrieval_cases": len(offered_kind), "completed_retrieval_cases": len(complete_kind),
            "completed_recall@8": mean([r["recall@8"] for r in complete_kind]),
            "offered_reference_recall@8": mean([r["reference_recall@8"] for r in offered_kind]),
            "delivered_recall@8": mean([r["recall@8"] if delivered(r) else 0 for r in offered_kind]),
        }
    status = "quality_failed" if any(violations.values()) else "complete"
    if not inventory_valid:
        status = "incomplete_inventory"
    if stopped:
        status = "incomplete_resource_stop"
    network_by_pid = {}
    for row in rows:
        if "pid" in row:
            pid = str(row["pid"])
            network_by_pid[pid] = max(network_by_pid.get(pid, 0), row.get("network_attempts", 0))
    return {"config": config, "status": status, "planned_requests": planned,
            "inventory_valid": inventory_valid, "quality_by_kind": quality_by_kind,
            "offered": len(rows), "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "completed_late": sum(not r["within_deadline"] for r in completed),
            **violations, "startup_wall_seconds": startup, "measurement_and_drain_seconds": elapsed,
            "completion_qps_including_drain": len(completed)/elapsed,
            "completion_qps_in_arrival_window": (sum(r["finished_from_start"] <= config["duration"]
                 for r in completed)/config["duration"]) if config["mode"] == "open" else None,
            "completed_retrieval_cases": len(actual), "offered_retrieval_cases": len(retrieval),
            "completed_recall@8": mean([r["recall@8"] for r in actual]),
            "completed_hit@8": mean([r["hit@8"] for r in actual]),
            "completed_reference_recall@8": mean([r["reference_recall@8"] for r in actual]),
            "offered_reference_recall@8": mean([r["reference_recall@8"] for r in retrieval]),
            "offered_reference_hit@8": mean([r["reference_hit@8"] for r in retrieval]),
            "delivered_recall@8": mean([r["recall@8"] if delivered(r) else 0 for r in retrieval]),
            "delivered_hit@8": mean([r["hit@8"] if delivered(r) else 0 for r in retrieval]),
            "offered_clarify_cases": len(clarify),
            "delivered_correct_clarification_rate": mean([float(delivered(r) and r["correct_clarification"])
                                                           for r in clarify]),
            "service_seconds": percentile([r["service_seconds"] for r in completed
                                            if r.get("service_seconds") is not None]),
            "queue_seconds": percentile([r["submitted_at"]-r["offered_at"] for r in completed]),
            "dispatch_to_worker_seconds": percentile([r["started_at"]-r["submitted_at"] for r in completed
                                                       if r.get("started_at") is not None]),
            "scheduled_to_worker_seconds": percentile([r["started_at"]-r["scheduled_at"] for r in completed
                                                        if r.get("started_at") is not None]),
            "end_to_end_seconds": percentile([r["observed_at"]-r["scheduled_at"] for r in completed]),
            "generator_lateness_seconds": percentile([r["offered_at"]-r["scheduled_at"] for r in rows]),
            "memory_cache_hits": sum(r["cache_hit"] is True for r in completed),
            "memory_cache_lookups": sum(r["cache_hit"] is not None for r in completed),
            "peak_sampled_worker_rss_mib": peak_rss, "minimum_sampled_system_available_mib": min_available,
            "network_attempts_by_pid": network_by_pid,
            "requests_by_pid": dict(Counter(r["pid"] for r in completed))}


def schedule_cases(reference, config):
    from ragrag.artifacts import fingerprint

    report_ids = sorted({r["report_id"] for r in reference if r["kind"] == "baseline"},
                        key=lambda x: fingerprint(["pressure-v1", x]))[:config["reports"]]
    allowed = {"baseline", "colloquial_wrapper", "metric_typo"}
    if config.get("mix") == "all":
        allowed = {r["kind"] for r in reference}
    eligible = [r for r in reference if r["report_id"] in report_ids and r["kind"] in allowed]
    if not eligible:
        raise ValueError("No eligible reference queries for this workload")
    rng = random.Random(20261023)
    # Shuffled complete decks: preserve failures and known weak questions, not only hits.
    size = config["requests"] if config["mode"] == "closed" else round(config["rate"]*config["duration"])
    if size < 1:
        raise ValueError("A workload must schedule at least one request")
    schedule = []
    while len(schedule) < size:
        deck = eligible.copy()
        rng.shuffle(deck)
        schedule.extend(deck)
    return [{**r, "index": i} for i, r in enumerate(schedule[:size])]


def run_scenario(config, schedule, output, args):
    import psutil

    from ragrag.artifacts import write_json, write_jsonl
    from ragrag.settings import ROOT

    destination = output / config["name"]
    destination.mkdir()
    write_jsonl(destination / "schedule.jsonl", schedule)
    workers = config["workers"]
    pools = [ProcessPoolExecutor(max_workers=1, initializer=initialize,
                                initargs=(str(ROOT), args.aliases, config["cache"])) for _ in range(workers)]
    rows, waiting, busy = [], deque(), {}
    pids, peak_rss, min_available = [], 0, float("inf")
    startup = time.perf_counter()
    stopped = False
    try:
        # Independent one-worker pools ensure every worker acknowledges initialization.
        warmup_cases = [case for case in schedule if case.get("resolved")]
        if not warmup_cases:
            raise ValueError("Workload needs at least one resolved query to warm every worker")
        ready = [pool.submit(request, warmup_cases[i % len(warmup_cases)]) for i, pool in enumerate(pools)]
        warmups = [future.result(timeout=120) for future in ready]
        pids = [r["pid"] for r in warmups]
        if len(set(pids)) != workers or any(r["error"] or r["network_attempts"] or r["wrong_report"]
                                           or not r["scope_matches_reference"] or r["loaded_reports"] < 1
                                           for r in warmups):
            raise RuntimeError("Worker initialization failed")
        write_json(destination / "warmups.json", warmups)
        startup = time.perf_counter()-startup
        start = time.perf_counter()
        next_index = 0
        next_slot = 0
        last_sample = start-1
        with (destination / "requests.jsonl").open("w", encoding="utf-8") as stream:
            def record(row):
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False)+"\n")
                stream.flush()

            def offer(index, scheduled, now):
                case = schedule[index]
                return {"index": index, "case_id": case["id"], "kind": case["kind"],
                        "expected": case["expected"], "reference_recall@8": case["metrics"]["recall@8"],
                        "reference_hit@8": case["metrics"]["hit@8"],
                        "scheduled_at": scheduled, "offered_at": now}

            while (next_index < len(schedule) or busy or waiting
                   or (config["mode"] == "open" and time.perf_counter() < start+config["duration"])):
                now = time.perf_counter()
                if now-last_sample >= .05:
                    rss = 0
                    for pid in pids:
                        try:
                            rss += psutil.Process(pid).memory_info().rss/1024**2
                        except psutil.NoSuchProcess:
                            pass
                    available = psutil.virtual_memory().available/1024**2
                    peak_rss, min_available = max(peak_rss, rss), min(min_available, available)
                    if rss > args.max_rss_mib or available < args.min_available_mib:
                        stopped = True
                    last_sample = now
                for slot, (future, row) in list(busy.items()):
                    if not future.done():
                        continue
                    observed = time.perf_counter()
                    try:
                        result = future.result()
                    except Exception as exc:
                        # A process crash is a failed completed request, never silently dropped.
                        result = {"error": type(exc).__name__, "pid": pids[slot], "started_at": None,
                                  "finished_at": observed, "service_seconds": None,
                                  "wrong_report": False, "scope_matches_reference": False,
                                  "ranking_matches_reference": False, "recall@8": 0, "hit@8": 0,
                                  "resolved": "", "correct_clarification": False,
                                  "cache_hit": None, "network_attempts": 0}
                    row.update(result, outcome=result.get("outcome", "completed"), observed_at=observed,
                               finished_from_start=result["finished_at"]-start,
                               within_deadline=observed-row["scheduled_at"] <= config["deadline"])
                    record(row)
                    del busy[slot]
                # Check both here and at worker entry; running work drains after its deadline.
                now = time.perf_counter()
                remaining = deque()
                for row in waiting:
                    if now-row["scheduled_at"] >= config["deadline"] or stopped:
                        record({**row, "outcome": "resource_stop" if stopped else "expired_in_queue"})
                    else:
                        remaining.append(row)
                waiting = remaining
                if config["mode"] == "open":
                    while next_index < len(schedule) and start+next_index/config["rate"] <= now:
                        row = offer(next_index, start+next_index/config["rate"], now)
                        if stopped:
                            record({**row, "outcome": "resource_stop"})
                        elif len(waiting)+len(busy) >= workers+config["queue"]:
                            record({**row, "outcome": "rejected_queue_full"})
                        elif now-row["scheduled_at"] >= config["deadline"]:
                            record({**row, "outcome": "expired_at_arrival"})
                        else:
                            waiting.append(row)
                        next_index += 1
                else:
                    while next_index < len(schedule) and len(waiting)+len(busy) < workers:
                        row = offer(next_index, now, now)
                        if stopped:
                            record({**row, "outcome": "resource_stop"})
                        else:
                            waiting.append(row)
                        next_index += 1
                # Rotate idle slots so low-rate arrivals also exercise every process.
                slots = [(next_slot+i) % workers for i in range(workers)]
                for slot in slots:
                    if slot in busy or not waiting:
                        continue
                    row = waiting.popleft()
                    row["submitted_at"] = time.perf_counter()
                    if row["submitted_at"]-row["scheduled_at"] >= config["deadline"]:
                        record({**row, "outcome": "expired_in_queue"})
                        continue
                    try:
                        future = pools[slot].submit(request, schedule[row["index"]],
                                                    row["scheduled_at"], config["deadline"])
                    except Exception as exc:
                        record({**row, "outcome": "dispatch_failed", "error": type(exc).__name__})
                        continue
                    busy[slot] = (future, row)
                    next_slot = (slot+1) % workers
                if len(rows) and len(rows) % 100 == 0 and len(rows) != getattr(run_scenario, "last_print", -1):
                    print(json.dumps({"scenario": config["name"], "accounted": len(rows),
                                      "total": len(schedule), "pending": len(waiting)+len(busy)}), flush=True)
                    run_scenario.last_print = len(rows)
                time.sleep(.001)
        elapsed = time.perf_counter()-start
    finally:
        shutdown = time.perf_counter()
        for pool in pools:
            pool.shutdown(wait=True, cancel_futures=True)
        shutdown = time.perf_counter()-shutdown
    if len(rows) != len(schedule) or len({r["index"] for r in rows}) != len(schedule):
        raise AssertionError("Every offered request must be accounted exactly once")
    summary = summarize(rows, config, startup, elapsed, peak_rss, min_available, stopped)
    summary["shutdown_seconds"] = shutdown
    write_json(destination / "summary.json", summary)
    print(json.dumps(summary), flush=True)
    return summary


def run(args):
    from ragrag.artifacts import fingerprint, read_jsonl, write_json
    from ragrag.settings import ROOT

    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    reference_path = ROOT / args.reference
    plan_path = ROOT / args.plan
    reference = read_jsonl(reference_path)
    configs = json.loads(plan_path.read_text(encoding="utf-8"))
    for config in configs:
        if not 1 <= config["workers"] <= 4 or not 1 <= config["cache"] <= 8:
            raise ValueError("This machine's experiment supports 1..4 workers and 1..8 report slots")
        if config["mode"] not in {"open", "closed"} or config["deadline"] <= 0:
            raise ValueError("Invalid load mode or deadline")
        if config["mode"] == "open" and (config["rate"] <= 0 or config["duration"] <= 0 or config["queue"] < 0):
            raise ValueError("Invalid open-loop configuration")
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    reference_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    schedules = [schedule_cases(reference, config) for config in configs]
    write_json(output / "commitment.json", {
        "plan": configs, "reference": args.reference, "reference_sha256": reference_hash,
        "schedule_hashes": [fingerprint(s) for s in schedules], "api_usage_before": before,
        "limits": {"worker_rss_mib": args.max_rss_mib, "system_available_mib": args.min_available_mib},
        "boundary": "Local process and bounded queue harness; no HTTP, embeddings, rerank, or generation. "
                    "One sequential retriever per worker; native threads=1; startup measured separately. "
                    "Fresh processes, warm disk/OS caches, each worker executes one excluded resolved-query "
                    "warmup, loading one report; this does not warm its entire report cache. Idle worker "
                    "selection rotates. The open-loop observation window lasts at least its planned duration. "
                    "Shared workstation, not dedicated hardware. No independent new ground truth. "
                    "Deadline measured to parent observation; running requests drain after deadline. "
                    "Rejected, expired, late, and failed arrivals contribute zero delivered Recall. "
                    "Queue and deadline exist in this harness only; production CLI has no admission control.",
    })
    summaries = []
    for config, schedule in zip(configs, schedules, strict=True):
        summaries.append(run_scenario(config, schedule, output, args))
        write_json(output / "progress.json", summaries)
        if summaries[-1]["status"] == "incomplete_resource_stop":
            break
    after = hashlib.sha256(ledger.read_bytes()).hexdigest()
    summary = {"runs": summaries, "planned_runs": len(configs),
               "planned_requests": sum(len(s) for s in schedules),
               "offered_requests": sum(s["offered"] for s in summaries),
               "api_usage_sha256": after, "api_usage_unchanged": before == after,
               "reference_unchanged": reference_hash == hashlib.sha256(reference_path.read_bytes()).hexdigest()}
    write_json(output / "summary.json", summary)
    if not summary["api_usage_unchanged"] or not summary["reference_unchanged"]:
        raise AssertionError("Input or API ledger changed")
    if any(any(r["network_attempts_by_pid"].values()) for r in summaries):
        raise AssertionError("Network attempted")
    if len(summaries) != len(configs) or any(r["status"] != "complete" for r in summaries):
        raise AssertionError("Pressure run incomplete or quality regression found; see artifacts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", default="runs/offline-research-20261023/regression-v2/results.jsonl")
    parser.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-rss-mib", type=float, default=1800)
    parser.add_argument("--min-available-mib", type=float, default=450)
    run(parser.parse_args())
