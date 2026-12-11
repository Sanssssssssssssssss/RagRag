"""Check that a result still matches its frozen source, data and selection."""

import argparse
import json
import subprocess
import zipfile
from importlib.metadata import version
from pathlib import Path

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.experiment import code_fingerprint, evaluate_holdout
from ragrag.prepare import parse_report, report_metadata
from ragrag.settings import ROOT


def verify(name):
    target = ROOT / "runs" / name
    commitment = json.loads((target / "commitment.json").read_text(encoding="utf-8"))
    selection = json.loads((target / "selection.json").read_text(encoding="utf-8"))
    prepared = ROOT / "data/prepared/cfqa-v1"
    with zipfile.ZipFile(target / "source.zip") as archive:
        archived = {str(Path(item)): archive.read(item).decode("utf-8").replace("\r\n", "\n")
                    for item in sorted(archive.namelist())}
    current = {str(path.relative_to(ROOT)): path.read_text(encoding="utf-8")
               for path in (ROOT / "src").rglob("*.py")}
    changed = sorted(key for key in current.keys() | archived.keys() if current.get(key) != archived.get(key))
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    reparsed = []
    for report in manifest["reports"]:
        pages, audit = parse_report(
            (ROOT / "data/raw/reports" / f"{report['report_id']}.txt").read_bytes(),
            report_metadata(report["filename"]),
        )
        if audit["parse_error_lines"]:
            raise ValueError("Current parser rejects an evaluation report")
        reparsed.extend(pages)
    checks = {
        "archived_source_matches": fingerprint(archived) == commitment["code_hash"],
        "corpus_matches": fingerprint(read_jsonl(prepared / "pages.jsonl")) == commitment["dataset_hash"],
        "current_parser_produces_same_corpus": fingerprint(reparsed) == commitment["dataset_hash"],
        "runtime_source_matches": not (set(changed) - {str(Path("src/ragrag/prepare.py"))}),
        "selection_commitment_matches": selection["commitment_hash"] == fingerprint(commitment),
        "haystack_revision_matches": subprocess.check_output(
            ["git", "-C", str(ROOT / "vendor/haystack"), "rev-parse", "HEAD"], text=True,
        ).strip() == commitment["haystack_sha"],
        "haystack_checkout_clean": not subprocess.check_output(
            ["git", "-C", str(ROOT / "vendor/haystack"), "status", "--porcelain"], text=True,
        ).strip(),
    }
    for split, expected in commitment["split_hashes"].items():
        checks[f"{split}_matches"] = fingerprint(read_jsonl(prepared / f"{split}.jsonl")) == expected
    if not (target / "holdout-summary.json").exists():
        raise ValueError("Verify an already completed run; this command will not evaluate a new holdout")
    try:
        evaluate_holdout(name)
    except ValueError as error:
        checks["holdout_overwrite_rejected"] = str(error).startswith("Holdout already evaluated")
    else:
        checks["holdout_overwrite_rejected"] = False
    result = {
        "checks": checks, "all_passed": all(checks.values()),
        "current_source_matches_frozen_source": code_fingerprint() == commitment["code_hash"],
        "changed_source_files": changed,
        "boundary": "Only the ingestion parser may differ, and its output must be identical on the frozen corpus. Retrieval, generation, Agent and metrics must match the archived source.",
        "versions": {name: version(name) for name in (
            "haystack-ai", "qdrant-haystack", "qdrant-client", "bm25s", "jieba", "openai",
        )},
    }
    write_json(target / "verification.json", result)
    print(json.dumps(result, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    verify(parser.parse_args().name)
