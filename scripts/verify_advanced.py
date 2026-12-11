"""Check frozen code, source data, company separation and immutable test receipts."""

import argparse
import json
import subprocess
import zipfile
from importlib.metadata import version
from pathlib import Path

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.benchmark import holdout
from ragrag.experiment import code_fingerprint
from ragrag.settings import ROOT, provider_settings


def verify(name):
    root = ROOT / "runs" / name
    commitment = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    data = ROOT / "data/prepared" / commitment["config"]["dataset"]
    splits = {split: read_jsonl(data / f"{split}.jsonl") for split in ("train", "dev", "test")}
    companies = {split: {row["stock_code"] for row in rows} for split, rows in splits.items()}
    previous = json.loads((ROOT / "data/prepared/cfqa-v1/manifest.json").read_text(encoding="utf-8"))
    old_companies = {row["stock_code"] for row in previous["reports"]}
    with zipfile.ZipFile(root / "source.zip") as archive:
        archived = {str(Path(item)): archive.read(item).decode("utf-8").replace("\r\n", "\n")
                    for item in sorted(archive.namelist())}
    settings = provider_settings()
    checks = {
        "source_snapshot_matches": fingerprint(archived) == commitment["code_hash"],
        "runtime_source_matches": code_fingerprint() == commitment["code_hash"],
        "corpus_matches": fingerprint(read_jsonl(data / "pages.jsonl")) == commitment["dataset_hash"],
        "selection_matches": fingerprint(commitment) == selection["commitment_hash"],
        "models_match": all(settings[key] == value for key, value in commitment["models"].items()),
        "company_splits_disjoint": not (
            companies["train"] & companies["dev"] or companies["train"] & companies["test"]
            or companies["dev"] & companies["test"]
        ),
        "all_companies_new": not (set.union(*companies.values()) & old_companies),
        "haystack_checkout_clean": not subprocess.check_output(
            ["git", "-C", str(ROOT / "vendor/haystack"), "status", "--porcelain"], text=True,
        ).strip(),
    }
    for split, rows in splits.items():
        checks[f"{split}_matches"] = fingerprint(rows) == commitment["split_hashes"][split]
    if not (root / "holdout-summary.json").exists():
        raise ValueError("Only verify a completed test run")
    try:
        holdout(name)
    except ValueError as error:
        checks["holdout_overwrite_rejected"] = str(error).startswith("Holdout already started")
    else:
        checks["holdout_overwrite_rejected"] = False
    expected_ids = {row["id"] for row in splits["test"]}
    for path in root.glob("*/test.jsonl"):
        rows = read_jsonl(path)
        checks[f"{path.parent.name}_test_complete"] = (
            len(rows) == len(expected_ids) and {row["id"] for row in rows} == expected_ids
        )
    for path in root.glob("*/answers.jsonl"):
        rows = read_jsonl(path)
        checks[f"{path.parent.name}_answers_complete"] = (
            len(rows) == len(expected_ids) and {row["id"] for row in rows} == expected_ids
        )
    result = {
        "checks": checks, "all_passed": all(checks.values()),
        "company_counts": {split: len(codes) for split, codes in companies.items()},
        "versions": {package: version(package) for package in (
            "haystack-ai", "qdrant-haystack", "qdrant-client", "bm25s", "jieba", "openai",
        )},
        "haystack_commit": subprocess.check_output(
            ["git", "-C", str(ROOT / "vendor/haystack"), "rev-parse", "HEAD"], text=True,
        ).strip(),
    }
    write_json(root / "verification.json", result)
    print(json.dumps(result, indent=2))
    if not result["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    verify(parser.parse_args().name)
