"""Verify that the post-test budget repair preserved evidence and successful results."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.experiment import code_fingerprint
from ragrag.settings import ROOT


def answer_hash(row):
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def verify(name):
    root = ROOT / "runs" / name
    recovery = root / "answer-recovery"
    manifest = json.loads((recovery / "manifest.json").read_text(encoding="utf-8"))
    commitment = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(recovery / "source.zip") as archive:
        snapshot = {str(Path(item)): archive.read(item).decode("utf-8").replace("\r\n", "\n")
                    for item in archive.namelist()}
    checks = {
        "current_source_matches_recovery_snapshot": code_fingerprint() == manifest["recovery_code_hash"],
        "archived_recovery_source_matches": fingerprint(snapshot) == manifest["recovery_code_hash"],
        "original_source_reference_matches": manifest["original_code_hash"] == commitment["code_hash"],
        "only_generation_changed": manifest["changed_source_files"] == [str(Path("src/ragrag/generation.py"))],
    }
    for name in manifest["configs"]:
        original = {row["id"]: row for row in read_jsonl(root / name / "answers.jsonl")}
        judged = read_jsonl(root / name / "answers-judged.jsonl")
        recovered = {row["id"]: row for row in read_jsonl(recovery / name / "answers.jsonl")}
        final_judged = read_jsonl(recovery / name / "answers-judged.jsonl")
        checks[f"{name}_first_pass_preserved"] = (
            len(judged) == len(original) and all(row["answer_sha256"] == answer_hash(original[row["id"]])
                                               for row in judged)
        )
        checks[f"{name}_successful_answers_preserved"] = all(
            row == recovered[key] for key, row in original.items() if not row.get("error")
        )
        checks[f"{name}_all_questions_retained"] = set(original) == set(recovered) == {
            row["id"] for row in final_judged
        } and len(final_judged) == len(original)
        checks[f"{name}_judgments_bound_to_actual_answers"] = all(
            row["answer_sha256"] == answer_hash(recovered[row["id"]]) for row in final_judged
        )
    result = {"all_passed": all(checks.values()), "checks": checks,
              "boundary": "Original holdout used the original source snapshot; only generation budget recovery changed afterward."}
    write_json(recovery / "verification.json", result)
    print(json.dumps(result, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    verify(parser.parse_args().name)
