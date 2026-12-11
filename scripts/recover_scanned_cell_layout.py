"""Apply the fixed closed-cell layout procedure to source-flagged scanned reports."""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.settings import ROOT


def run(args):
    batch, output = ROOT / args.batch, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    source_progress = json.loads((batch / "progress.json").read_text(encoding="utf-8"))
    completed = {row["report_id"]: row for row in source_progress}
    if any(rid not in completed for rid in args.reports):
        raise ValueError("Every selected report must have a completed OCR overlay")
    jobs = []
    for rid in args.reports:
        pages = [row["page"] for row in completed[rid]["quality"]["flagged_pages"]]
        base = batch / rid / "overlay"
        manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
        jobs.append({"report_id": rid, "pages": pages, "source_manifest": manifest,
                     "manifest_sha256": hashlib.sha256((base / "manifest.json").read_bytes()).hexdigest()})
    frozen = Path(__file__).resolve().parents[1]
    if not frozen.is_relative_to(ROOT / "runs"):
        raise ValueError("Run this orchestrator through run_frozen.py")
    write_json(output / "commitment.json", {
        "source_batch": args.batch, "source_progress_hash": fingerprint(source_progress), "jobs": jobs,
        "min_confidence": 90, "source_runtime": str(frozen.relative_to(ROOT)),
        "boundary": "All completed source-flagged pages in the explicitly selected reports, with no QA labels "
                    "or model outcomes used for selection. Closed cells and character conservation govern changes; "
                    "this does not certify numerical accuracy or accounting column assignment.",
    })

    def recover(job):
        rid = job["report_id"]
        destination = output / rid
        destination.mkdir()
        stages = [
            ("cells", "scripts/benchmark_table_cells.py", [
                "--images", str(batch / rid / "images"), "--output", str(destination / "cells"),
                "--pages", *map(str, job["pages"])]),
            ("layout", "scripts/reassemble_ocr_wrapped_numbers.py", [
                "--base", str(batch / rid / "overlay"), "--cells", str(destination / "cells"),
                "--output", str(destination / "overlay"), "--min-confidence", "90"]),
        ]
        receipt = {"report_id": rid, "selected_pages": len(job["pages"]), "stages": []}
        if not job["pages"]:
            return {**receipt, "status": "no_flagged_pages"}
        for stage, script, arguments in stages:
            command = [
                sys.executable, "-u", str(ROOT / "scripts/run_frozen.py"),
                "--runtime", str(destination / f"runtime-{stage}"),
                "--source-runtime", str(frozen.relative_to(ROOT)), script, *arguments,
            ]
            with (destination / f"{stage}.log").open("w", encoding="utf-8") as log:
                response = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
            receipt["stages"].append({"stage": stage, "exit_code": response.returncode})
            if response.returncode:
                return {**receipt, "status": "failed"}
        summary = json.loads((destination / "overlay/summary.json").read_text(encoding="utf-8"))
        pages = read_jsonl(destination / "overlay/pages.jsonl")
        return {**receipt, "status": "complete", **summary,
                "remaining_flagged_pages": sum(bool(page["extraction"].get("malformed_grouped_numbers"))
                                               for page in pages)}

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(recover, job) for job in jobs]):
            receipt = future.result()
            results.append(receipt)
            write_json(output / "progress.json", results)
            print(json.dumps(receipt), flush=True)
    write_json(output / "summary.json", {
        "reports": len(results), "failures": sum(row["status"] == "failed" for row in results),
        "joined_cells": sum(row.get("joined_cells", 0) for row in results), "results": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--reports", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args())
