"""Reuse successful judgments verbatim; evaluate only recovered or errored records once."""

import argparse
import hashlib
import json

from judge_answers import judge_file

from ragrag.artifacts import read_jsonl, write_json, write_jsonl
from ragrag.settings import ROOT


def run(name):
    root = ROOT / "runs" / name
    recovery = root / "answer-recovery"
    receipt = json.loads((recovery / "manifest.json").read_text(encoding="utf-8"))
    for path in sorted(recovery.glob("*/answers.jsonl")):
        source = root / path.parent.name / "answers-judged.jsonl"
        previous = read_jsonl(source)
        answers = read_jsonl(path)
        hashes = {row["id"]: hashlib.sha256(
            json.dumps(row, ensure_ascii=False, sort_keys=True).encode(),
        ).hexdigest() for row in answers}
        if {row["id"] for row in previous} != set(hashes):
            raise ValueError("First-pass judging must finish before recovery")
        destination = path.with_name("answers-judged.jsonl")
        if destination.exists():
            raise ValueError("Preserve the existing recovered judgment")
        kept = [row for row in previous
                if not row.get("judge_error") and row["answer_sha256"] == hashes[row["id"]]]
        write_jsonl(destination, kept)
        judge_file(path, resume=True, max_tokens=4000)
        receipt["configs"][path.parent.name]["retained_judgments"] = len(kept)
        receipt["configs"][path.parent.name]["new_judgments"] = len(answers) - len(kept)
        receipt["judge_policy"] = (
            "Retain all successful judgments, including incorrect scores. Grade only changed recovered answers "
            "or previous judge errors once at 4000 tokens. Same model and prompt."
        )
        write_json(recovery / "manifest.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    run(parser.parse_args().name)
