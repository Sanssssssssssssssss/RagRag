"""Run a fixed experiment queue from one verified source snapshot."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ragrag.artifacts import fingerprint, write_json
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    frozen = Path(__file__).resolve().parents[1]
    if not frozen.is_relative_to(ROOT / "runs"):
        raise ValueError("Start the queue with run_frozen.py")
    jobs, plans = [], []
    for path in args.plans:
        plan_path = ROOT / path
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        plans.append({"file": path, "sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                      "not_before_utc": plan.get("not_before_utc")})
        for job in plan["jobs"]:
            if job.get("prepare_exit_code", 0) != 0:
                raise ValueError("An experiment failed its offline preparation")
            jobs.append({**job, "plan_not_before": plan.get("not_before_utc")})
    if len({str((ROOT / job["runtime"]).resolve()) for job in jobs}) != len(jobs):
        raise ValueError("Every experiment needs a distinct frozen runtime")
    for job in jobs:
        runtime = (ROOT / job["runtime"]).resolve()
        destination = (ROOT / job["output"]).resolve()
        script = (frozen / job["script"]).resolve()
        if (not runtime.is_relative_to(ROOT / "runs") or not destination.is_relative_to(ROOT / "runs")
                or not script.is_relative_to(frozen / "scripts") or not script.is_file()):
            raise ValueError("Experiment paths escaped the verified workspace")
        if runtime.exists() or destination.exists():
            raise FileExistsError("Queue cannot overwrite an existing runtime or output")
        if any(not (ROOT / path).resolve().is_relative_to(ROOT / "runs")
               for path in job.get("ready_files", [])):
            raise ValueError("Readiness receipts must stay in workspace runs")
    write_json(output / "commitment.json", {
        "plans": plans, "jobs_hash": fingerprint(jobs), "jobs": jobs, "max_processes": args.workers,
        "source_runtime": str(frozen.relative_to(ROOT)),
        "boundary": "Processes execute only the declared scripts through run_frozen.py. "
                    "Each inherits this verified source tree and keeps its own output and log.",
    })
    pending = list(enumerate(jobs))
    active, completed = {}, []
    last_report = 0
    try:
        while pending or active:
            now = datetime.now(timezone.utc)
            eligible = [
                item for item in pending
                if (not item[1]["plan_not_before"] or
                    datetime.fromisoformat(item[1]["plan_not_before"]).timestamp() <= now.timestamp())
                and all((ROOT / path).is_file() for path in item[1].get("ready_files", []))
            ]
            for index, job in eligible:
                if len(active) >= args.workers:
                    break
                pending.remove((index, job))
                log_path = output / f"job-{index}.log"
                log = log_path.open("w", encoding="utf-8")
                command = [
                    sys.executable, "-u", str(ROOT / "scripts/run_frozen.py"), "--runtime", job["runtime"],
                    "--source-runtime", str(frozen.relative_to(ROOT)), job["script"], *job["arguments"],
                ]
                process = subprocess.Popen(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                active[index] = {"process": process, "log": log, "job": job, "started_utc": now.isoformat()}
                print(json.dumps({"started": job["output"], "pid": process.pid}), flush=True)
            for index, state in list(active.items()):
                result = state["process"].poll()
                if result is None:
                    continue
                state["log"].close()
                receipt = {
                    "index": index, "output": state["job"]["output"], "pid": state["process"].pid,
                    "started_utc": state["started_utc"], "finished_utc": now.isoformat(), "exit_code": result,
                }
                completed.append(receipt)
                del active[index]
                print(json.dumps(receipt), flush=True)
            progress = {
                "updated_utc": now.isoformat(), "pending": [job["output"] for _, job in pending],
                "active": [{"output": state["job"]["output"], "pid": state["process"].pid,
                            "started_utc": state["started_utc"]} for state in active.values()],
                "completed": completed,
            }
            write_json(output / "progress.json", progress)
            if time.monotonic() - last_report >= 60:
                print(json.dumps({"pending": len(pending), "active": len(active), "completed": len(completed)}),
                      flush=True)
                last_report = time.monotonic()
            if pending or active:
                time.sleep(5)
    finally:
        for state in active.values():
            state["log"].close()
    write_json(output / "summary.json", {"jobs": len(jobs), "failed_processes": sum(
        row["exit_code"] != 0 for row in completed), "completed": completed})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plans", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("A positive process limit is required")
    run(options)
