"""Bounded concurrent offline lexical requests, one retriever instance per process."""

import argparse
import atexit
import hashlib
import json
import logging
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import offline_network

offline_network.block_network()
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_name] = "1"

_runtime = None


def initialize(workspace, aliases):
    global _runtime
    offline_network.block_network()
    import ragrag.settings
    ragrag.settings.ROOT = Path(workspace)
    from ragrag.archive import ArchiveRetriever
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    _runtime = ArchiveRetriever(aliases_path=Path(workspace) / aliases,
                                candidate={"rerank": False}, edge_policy="facts", max_loaded_reports=2)
    atexit.register(_runtime.close)


def request(case):
    from ragrag.artifacts import fingerprint
    started = time.perf_counter()
    _runtime.last_trace = {}
    docs, error = [], None
    try:
        docs = _runtime.search(case["question"])
    except Exception as exc:
        error = type(exc).__name__
    trace = _runtime.last_trace
    return {"index": case["index"], "case_id": case["id"], "pid": os.getpid(),
            "error": error, "service_seconds": time.perf_counter()-started,
            "correct_scope": bool(docs) and trace.get("report_id") == case["report_id"]
            and all(d.meta["report_id"] == case["report_id"] for d in docs),
            "same_ranking": fingerprint([(d.meta["page_id"], d.score) for d in docs]) == case["ranking_hash"],
            "loaded_reports": len(_runtime.loaded), "report_cache_hit": trace.get("report_memory_cache_hit"),
            "network_attempts": offline_network.ATTEMPTS}


def run(args):
    import numpy as np
    import psutil

    from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
    from ragrag.settings import ROOT
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    reference_path = ROOT / args.reference
    completion = json.loads((reference_path.parent / "summary.json").read_text(encoding="utf-8"))
    reference = read_jsonl(reference_path)
    if completion["overall"]["cases"] != len(reference):
        raise ValueError("Reference must be a completed inventory")
    reference_hash = hashlib.sha256(reference_path.read_bytes()).hexdigest()
    eligible = [r for r in reference if r["kind"] in {"baseline", "colloquial_wrapper", "metric_typo"}
                and r["expected"] == "retrieve" and r["resolved"] == r["report_id"] and not r["error"]]
    by_company = defaultdict(list)
    for row in eligible:
        by_company[row["company"]].append(row)
    selected = []
    for company in sorted(by_company):
        rows = sorted(by_company[company], key=lambda r: fingerprint(["load-v1", r["id"]]))
        report = rows[0]["report_id"]
        selected.extend([r for r in rows if r["report_id"] == report][:3])
    if len(selected) < 8:
        raise ValueError("Need at least eight known-good reference cases")
    schedule = [{**selected[i % len(selected)], "index": i} for i in range(args.requests)]
    write_jsonl(output / "schedule.jsonl", schedule)
    write_json(output / "commitment.json", {
        "concurrency": args.concurrency, "repeats": args.repeats, "requests_per_run": args.requests,
        "schedule_hash": fingerprint(schedule), "unique_queries": len(selected),
        "reference_sha256": reference_hash,
        "report_ids": sorted({r["report_id"] for r in selected}),
        "topology": "One sequential ArchiveRetriever per process; at most concurrency pending requests.",
        "cache_reports_per_process": 2, "native_threads_per_worker": 1,
        "max_worker_rss_mib": args.max_rss_mib,
        "boundary": "Real local lexical retrieval with synthetic closed-loop clients, no HTTP server, "
        "LLM, embedding or rerank. Disk/OS caches remain warm. First requests include worker startup "
        "in client latency. A one-second threshold is diagnostic, not a business SLO. "
        "This does not establish shared-instance thread safety or an arrival-rate saturation point.",
    })
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    summaries = []
    process = psutil.Process()
    for repeat in range(args.repeats):
        levels = args.concurrency if repeat % 2 == 0 else args.concurrency[::-1]
        for level in levels:
            destination = output / f"r{repeat}-c{level}"
            destination.mkdir()
            rows, peak_rss, submitted, stopped = [], 0, 0, False
            begin = time.perf_counter()
            with ProcessPoolExecutor(max_workers=level, initializer=initialize,
                                     initargs=(str(ROOT), args.aliases)) as pool:
                pending = {}

                def submit():
                    nonlocal submitted
                    sent = time.perf_counter()
                    future = pool.submit(request, schedule[submitted])
                    pending[future] = (sent, schedule[submitted]["index"])
                    submitted += 1

                for _ in range(min(level, len(schedule))):
                    submit()
                with (destination / "requests.jsonl").open("w", encoding="utf-8") as stream:
                    while pending:
                        ready, _ = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
                        rss = 0
                        for child in process.children(recursive=True):
                            try:
                                rss += child.memory_info().rss
                            except (psutil.NoSuchProcess, psutil.AccessDenied):
                                pass
                        peak_rss = max(peak_rss, rss)
                        if rss > args.max_rss_mib * 1024**2:
                            stopped = True
                        for future in ready:
                            sent, index = pending.pop(future)
                            try:
                                row = future.result()
                            except Exception as exc:
                                row = {"index": index, "error": type(exc).__name__, "correct_scope": False,
                                       "same_ranking": False, "service_seconds": None}
                            row["client_seconds"] = time.perf_counter()-sent
                            rows.append(row)
                            stream.write(json.dumps(row) + "\n")
                            stream.flush()
                            if submitted < len(schedule) and not stopped:
                                submit()
            wall = time.perf_counter()-begin
            def percentiles(key):
                values = [r[key] for r in rows if r.get(key) is not None]
                return {f"p{p}_seconds": float(np.percentile(values, p)) for p in (50, 95, 99)} if values else {}
            summary = {"repeat": repeat, "concurrency": level, "planned": len(schedule),
                       "completed": len(rows), "stopped_for_memory": stopped,
                       "errors": sum(bool(r["error"]) for r in rows),
                       "wrong_or_empty_scope": sum(not r["correct_scope"] for r in rows),
                       "ranking_mismatches": sum(not r["same_ranking"] for r in rows),
                       "network_attempts": max((r.get("network_attempts", 0) for r in rows), default=0),
                       "maximum_loaded_reports": max((r.get("loaded_reports", 0) for r in rows), default=0),
                       "wall_seconds_including_startup_shutdown": wall,
                       "requests_per_second_including_startup_shutdown": len(rows)/wall,
                       "service_latency": percentiles("service_seconds"), "client_latency": percentiles("client_seconds"),
                       "client_over_one_second": sum(r["client_seconds"] > 1 for r in rows),
                       "peak_sampled_worker_rss_mib": peak_rss/1024**2,
                       "requests_by_pid": dict(Counter(r.get("pid", "failed") for r in rows))}
            summaries.append(summary)
            write_json(destination / "summary.json", summary)
            write_json(output / "progress.json", summaries)
            print(json.dumps(summary), flush=True)
    unchanged = before == hashlib.sha256(ledger.read_bytes()).hexdigest()
    if hashlib.sha256(reference_path.read_bytes()).hexdigest() != reference_hash:
        raise ValueError("Reference changed during load test")
    write_json(output / "summary.json", {"runs": summaries, "api_usage_unchanged": unchanged,
                                        "planned_total": args.requests * args.repeats * len(args.concurrency)})
    if not unchanged or any(r["network_attempts"] for r in summaries):
        raise AssertionError("Offline accounting boundary was violated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--requests", type=int, default=96)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--max-rss-mib", type=int, default=3000)
    options = parser.parse_args()
    if min(options.concurrency) < 1 or max(options.concurrency) > 4 or options.requests < 1 or options.repeats < 1:
        parser.error("Choose concurrency 1..4 and positive request/repeat counts")
    run(options)
