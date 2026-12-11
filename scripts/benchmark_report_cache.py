"""Measure report cache capacity with identical queries in isolated worker processes."""

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.settings import ROOT


def worker(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    schedule = read_jsonl(ROOT / args.schedule)
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, candidate={"rerank": False},
                               edge_policy="facts", max_loaded_reports=args.capacity)
    process, records, stopped = psutil.Process(), [], False
    try:
        with (output / "queries.jsonl").open("w", encoding="utf-8") as stream:
            for number, case in enumerate(schedule, 1):
                started = time.perf_counter()
                row = dict(case)
                try:
                    docs = runtime.search(case["question"])
                    if not docs or any(doc.meta["report_id"] != case["report_id"] for doc in docs):
                        raise ValueError("Wrong report or empty retrieval")
                    row.update(ranking_hash=fingerprint([(doc.meta["page_id"], doc.score) for doc in docs]),
                               trace=runtime.last_trace)
                except Exception as error:
                    row["error"] = type(error).__name__
                row.update(seconds=time.perf_counter() - started, rss_bytes=process.memory_info().rss)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                records.append(row)
                if number % 32 == 0 or number == len(schedule):
                    print(json.dumps({"capacity": args.capacity, "completed": number, "total": len(schedule),
                                      "rss_mib": row["rss_bytes"] / 1024**2}), flush=True)
                if row["rss_bytes"] > args.max_rss_mib * 1024**2:
                    stopped = True
                    break
                if len(records) >= 3 and all("error" in item for item in records[-3:]):
                    stopped = True
                    break
    finally:
        runtime.close()
    summary = {"capacity": args.capacity, "planned": len(schedule), "completed": len(records),
               "errors": sum("error" in row for row in records), "stopped": stopped,
               "peak_sampled_rss_mib": max(row["rss_bytes"] for row in records) / 1024**2, "phases": {}}
    for phase in dict.fromkeys(row["phase"] for row in schedule):
        rows = [row for row in records if row["phase"] == phase]
        if rows:
            summary["phases"][phase] = {
                "queries": len(rows), "memory_hits": sum(row.get("trace", {}).get("report_memory_cache_hit", False)
                                                       for row in rows),
                "p50_seconds": float(np.median([row["seconds"] for row in rows])),
                "p95_seconds": float(np.percentile([row["seconds"] for row in rows], 95)),
                "total_seconds": sum(row["seconds"] for row in rows),
            }
    write_json(output / "summary.json", summary)


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    quality = read_jsonl(ROOT / "runs/longrun-20261021/source-quality-v1/reports.jsonl")
    reports = sorted((row["report_id"] for row in quality if not row.get("all_content_missing")
                      and not row.get("error") and 100 <= row["recorded_pages"] <= 400),
                     key=lambda rid: fingerprint(["cache-workload-v1", rid]))[:32]
    schedule = []
    for phase, sequence in [
        ("scan32", reports), ("hot4", [reports[i % 4] for i in range(96)]),
        ("hot12", [reports[i % 12] for i in range(96)]),
        ("mixed", [reports[i % 4] if i % 5 else reports[4 + i % 28] for i in range(96)]),
    ]:
        for rid in sequence:
            code, year = rid.split("-")
            schedule.append({"index": len(schedule), "phase": phase, "report_id": rid,
                             "question": f"{code} {year}年营业收入和净利润"})
    write_jsonl(output / "schedule.jsonl", schedule)
    write_json(output / "commitment.json", {
        "capacities": args.capacities, "repetitions": args.repetitions, "schedule_hash": fingerprint(schedule),
        "queries_per_worker": len(schedule), "report_ids": reports, "aliases": args.aliases,
        "max_rss_mib": args.max_rss_mib,
        "boundary": "Synthetic sequential report-local lexical workload; no model API, no QA labels. "
                    "Each capacity uses a fresh process. Disk and OS caches remain warm; rounds reverse "
                    "capacity order. This does not measure multi-user throughput or end-to-end answer latency.",
    })
    frozen = Path(__file__).resolve().parents[1]
    bootstrap = (
        "import runpy,sys;from pathlib import Path;"
        "workspace,frozen,script,*arguments=sys.argv[1:];"
        "sys.path[:0]=[str(Path(frozen)/'src'),str(Path(frozen)/'scripts')];"
        "import ragrag.settings;ragrag.settings.ROOT=Path(workspace);"
        "sys.argv=[script,*arguments];runpy.run_path(script,run_name='__main__')"
    )
    summaries, expected, mismatches = [], {}, []
    for repeat in range(args.repetitions):
        capacities = args.capacities if repeat % 2 == 0 else args.capacities[::-1]
        for capacity in capacities:
            destination = output / f"r{repeat}-c{capacity}"
            subprocess.run([
                sys.executable, "-u", "-c", bootstrap, str(ROOT), str(frozen), str(Path(__file__).resolve()),
                "--worker", "--output", str(destination), "--schedule", str(output / "schedule.jsonl"),
                "--aliases", args.aliases, "--capacity", str(capacity),
                "--max-rss-mib", str(args.max_rss_mib),
            ], check=True)
            summary = json.loads((destination / "summary.json").read_text(encoding="utf-8"))
            summary["repeat"] = repeat
            summaries.append(summary)
            for row in read_jsonl(destination / "queries.jsonl"):
                if "ranking_hash" not in row:
                    continue
                previous = expected.setdefault(row["question"], row["ranking_hash"])
                if row["ranking_hash"] != previous:
                    mismatches.append({"repeat": repeat, "capacity": capacity, "index": row["index"]})
            write_json(output / "progress.json", summaries)
    write_json(output / "summary.json", {"workers": summaries, "ranking_mismatches": mismatches,
                                        "unique_queries": len(expected)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", required=True)
    parser.add_argument("--capacities", type=int, nargs="+", default=[2, 4, 8, 16])
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--max-rss-mib", type=int, default=2400)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--capacity", type=int)
    parser.add_argument("--schedule")
    options = parser.parse_args()
    if options.worker:
        worker(options)
    else:
        if not options.capacities or len(set(options.capacities)) != len(options.capacities):
            parser.error("Choose distinct positive cache capacities")
        if min(options.capacities) < 1 or options.repetitions < 1:
            parser.error("Capacities and repetitions must be positive")
        run(options)
