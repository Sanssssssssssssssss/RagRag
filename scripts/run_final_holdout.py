"""Freeze train/dev selection, then execute one company holdout comparison."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ragrag.artifacts import write_json
from ragrag.settings import ROOT

REVIEWS = {
    "context_train": ("context-source-review-train-v1", "context-budget-train-v1-resumed-v1"),
    "context_dev": ("context-source-review-dev-v1", "context-budget-dev-v1"),
    "prompt_train": ("prompt-source-review-v1-resumed-v1", "prompt-replication-v1"),
    "prompt_dev": ("prompt-source-review-dev-v1", "prompt-dev-v1"),
}


def run(args):
    output = (ROOT / args.output).resolve()
    frozen = Path(__file__).resolve().parents[1]
    if not frozen.is_relative_to(ROOT / "runs") or not output.is_relative_to(ROOT / "runs"):
        raise ValueError("Use a frozen source tree and a workspace runs destination")
    output.mkdir(parents=True, exist_ok=False)
    base = ROOT / "runs/longrun-20261021"
    deadline = datetime.fromisoformat(args.ready_deadline)
    if deadline.tzinfo is None:
        raise ValueError("Readiness deadline needs an explicit UTC offset")
    steps = []

    def relative(path):
        return str(Path(path).relative_to(ROOT))

    def stage(name, script, arguments):
        runtime = output / "runtimes" / name
        command = [
            sys.executable, "-u", str(ROOT / "scripts/run_frozen.py"),
            "--runtime", relative(runtime), "--source-runtime", relative(frozen),
            "scripts/" + script, *map(str, arguments),
        ]
        started = datetime.now(timezone.utc).isoformat()
        print(json.dumps({"stage_started": name, "time": started}), flush=True)
        write_json(output / "progress.json", {"active": name, "completed": steps})
        with (output / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        steps.append({"stage": name, "started_utc": started,
                      "finished_utc": datetime.now(timezone.utc).isoformat(),
                      "exit_code": result.returncode})
        write_json(output / "progress.json", {"active": None, "completed": steps})
        print(json.dumps(steps[-1]), flush=True)
        if result.returncode:
            raise RuntimeError(f"Final holdout stage failed: {name}; preserve its log")

    protocol = base / "FINAL_HOLDOUT_PROTOCOL.md"
    write_json(output / "commitment.json", {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_runtime": relative(frozen), "workers": args.workers,
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "reviews": REVIEWS, "ready_deadline": args.ready_deadline,
        "boundary": "Wait for every declared train/dev review, apply the recorded selection rule, "
                    "then open the test questions exactly once for each fixed arm. All stages inherit "
                    "this source tree. Failures and unchanged responses are preserved. No test-driven tuning.",
    })
    pending = dict(REVIEWS)
    last_report = 0
    while pending:
        for key, (review, answers) in list(pending.items()):
            if not (base / review / "summary.json").is_file():
                continue
            stage(key + "-summary", "summarize_source_pairs.py", [
                "--review", relative(base / review), "--answers", relative(base / answers),
                "--output", relative(output / f"{key}.json"),
            ])
            del pending[key]
        if pending:
            if datetime.now(timezone.utc) >= deadline:
                raise TimeoutError("Training/development reviews not complete before readiness deadline")
            if time.monotonic() - last_report >= 60:
                print(json.dumps({"waiting_for": list(pending)}), flush=True)
                last_report = time.monotonic()
            time.sleep(5)

    selection_path = output / "selection.json"
    selection_args = []
    for key in REVIEWS:
        selection_args.extend(["--" + key.replace("_", "-"), relative(output / f"{key}.json")])
    stage("selection", "select_final_candidate.py",
          [*selection_args, "--output", relative(selection_path)])
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    selected = selection["selected"]
    common_retrieval = [
        "--split", "test", "--edge-policy", "facts",
        "--aliases", "runs/longrun-20261021/archive-aliases-v6/aliases.json",
    ]
    control, reranked = output / "retrieval-control", output / "retrieval-reranked"
    stage("retrieval-control", "benchmark_archive.py", [
        *common_retrieval, "--no-rerank", "--output", relative(control)])
    stage("retrieval-reranked", "benchmark_archive.py", [
        *common_retrieval, "--rerank", "--control", relative(control / "test.jsonl"),
        "--output", relative(reranked)])
    common_generation = [
        "--split", "test", "--control", relative(control / "test.jsonl"),
        "--reranked", relative(reranked / "test.jsonl"), "--workers", args.workers,
    ]
    identical = selection["candidate_identical_to_reranked_baseline"]
    baseline = output / "generation-baseline"
    baseline_arms = ["control", "reranked", "reranked_sources"] if identical else ["control", "reranked"]
    stage("generation-baseline", "benchmark_answers.py", [
        *common_generation, "--top-k", 8, "--prompt-profile", "baseline",
        "--arms", *baseline_arms, "--output", relative(baseline)])
    candidate = baseline
    if not identical:
        candidate = output / "generation-selected"
        stage("generation-selected", "benchmark_answers.py", [
            *common_generation, "--top-k", selected["context_pages"],
            "--prompt-profile", selected["prompt_profile"],
            "--arms", "reranked", "reranked_sources", "--output", relative(candidate)])
    arms = {
        "control": baseline / "control/answers.jsonl",
        "reranked": baseline / "reranked/answers.jsonl",
        "selected": candidate / "reranked/answers.jsonl",
        "selected_sources": candidate / "reranked_sources/answers.jsonl",
    }
    assembled = output / "answer-arms"
    stage("answer-arms", "assemble_answer_arms.py", [
        "--arms", *(f"{name}={relative(path)}" for name, path in arms.items()),
        "--output", relative(assembled)])
    pairs = ["control,reranked", "selected,selected_sources"]
    if not identical:
        pairs.append("reranked,selected")
    review = output / "source-review"
    stage("source-review", "judge_source_pairs.py", [
        "--answers", relative(assembled), "--pairs", *pairs, "--workers", args.workers,
        "--allow-generation-failures", "--output", relative(review)])
    stage("source-summary", "summarize_source_pairs.py", [
        "--answers", relative(assembled), "--review", relative(review),
        "--output", relative(output / "company-outcomes.json")])
    write_json(output / "summary.json", {
        "finished_utc": datetime.now(timezone.utc).isoformat(), "selected": selected,
        "candidate_identical_to_reranked_baseline": identical,
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "steps": steps, "boundary": "One fixed company holdout; same-model source review is not human accuracy.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--ready-deadline", required=True)
    options = parser.parse_args()
    if options.workers < 1:
        parser.error("Use a positive worker count")
    run(options)
