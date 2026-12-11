"""Measure original-question scope accuracy and CPU cost on exposed train/dev."""

import importlib.util
import json
import time

import numpy as np

from ragrag.archive import ReportArchive
from ragrag.artifacts import read_jsonl, write_json, write_jsonl
from ragrag.report_scope import ReportScope
from ragrag.settings import ROOT


def run():
    output = ROOT / "runs/longrun-20261021/scope-resolution-v2"
    output.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location(
        "prior_scope", ROOT / "runs/longrun-20261021/runtime-archive-soak-v3/src/ragrag/report_scope.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    archive = ReportArchive()
    manifest = json.loads((ROOT / "runs/longrun-20261021/archive-aliases-v6/aliases.json").read_text(encoding="utf-8"))
    aliases = {rid: report["aliases"] for rid, report in manifest["reports"].items()}
    scopes = {"prior": old.ReportScope(archive.reports, aliases),
              "current": ReportScope(archive.reports, aliases)}
    archive.close()
    cases = []
    for split in ("train", "dev"):
        for query in read_jsonl(ROOT / f"data/prepared/cfqa-v4/{split}.jsonl"):
            expected = {pid.split(":")[0] for pid in query["gold_pages"]}
            if len(expected) != 1:
                raise ValueError("Scope benchmark assumes one source report")
            cases.append({"id": query["id"], "question": query["question"], "split": split,
                          "expected": next(iter(expected))})
    results = []
    for number, case in enumerate(cases):
        row = dict(case)
        for name in (("prior", "current") if number % 2 else ("current", "prior")):
            started = time.perf_counter()
            result = scopes[name].resolve(case["question"])
            row[name] = {"seconds": time.perf_counter() - started, "trace": result,
                         "correct": result["report_id"] == case["expected"]}
        results.append(row)
        if (number + 1) % 100 == 0:
            print(json.dumps({"scope_queries": number + 1, "total": len(cases)}), flush=True)
    write_jsonl(output / "results.jsonl", results)
    summary = {}
    for name in scopes:
        times = [row[name]["seconds"] for row in results]
        summary[name] = {"queries": len(results), "correct": sum(row[name]["correct"] for row in results),
                         "p50_ms": float(np.median(times) * 1000),
                         "p95_ms": float(np.percentile(times, 95) * 1000)}
    write_json(output / "summary.json", {
        **summary, "boundary": "592 exposed train/dev questions, interleaved AB order; scope CPU time only.",
        "changed": [row["id"] for row in results if row["prior"]["trace"]["report_id"]
                    != row["current"]["trace"]["report_id"]],
    })
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    run()
