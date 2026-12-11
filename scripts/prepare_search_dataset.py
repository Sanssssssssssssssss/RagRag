"""Reuse development data; reserve new companies for one final evaluation."""

import json

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.prepare import prepare_dataset
from ragrag.settings import ROOT


def main():
    destination = ROOT / "data/prepared/cfqa-v3"
    if (destination / "manifest.json").exists():
        raise ValueError("Dataset already frozen")
    old = ROOT / "data/prepared/cfqa-v2"
    previous = [json.loads((ROOT / f"data/prepared/{name}/manifest.json").read_text(encoding="utf-8"))
                for name in ("cfqa-v1", "cfqa-v2")]
    excluded = {report["stock_code"] for manifest in previous for report in manifest["reports"]}
    fresh = prepare_dataset(
        (0, 0, 10), (0, 0, 80), dataset_name="cfqa-v3-fresh",
        exclude_companies=excluded, questions_per_report=8, one_report_per_company=True,
    )
    development = [report for report in previous[1]["reports"] if report["split"] != "test"]
    allowed = {report["report_id"] for report in development}
    pages = [page for page in read_jsonl(old / "pages.jsonl") if page["report_id"] in allowed]
    pages += read_jsonl(ROOT / "data/prepared/cfqa-v3-fresh/pages.jsonl")
    splits = {split: read_jsonl(old / f"{split}.jsonl") for split in ("train", "dev")}
    splits["test"] = read_jsonl(ROOT / "data/prepared/cfqa-v3-fresh/test.jsonl")
    assert splits["test"]
    companies = {split: {q["stock_code"] for q in rows} for split, rows in splits.items()}
    assert not (companies["test"] & excluded)
    assert not (companies["train"] & companies["dev"])
    write_jsonl(destination / "pages.jsonl", pages)
    for split, rows in splits.items():
        write_jsonl(destination / f"{split}.jsonl", rows)
    manifest = {
        **fresh, "dataset": "CFQA v3: v2 train/dev + fresh test companies",
        "reports": development + fresh["reports"], "pages": len(pages),
        "questions": {key: len(rows) for key, rows in splits.items()},
        "corpus_hash": fingerprint(pages),
        "split_hashes": {key: fingerprint(rows) for key, rows in splits.items()},
        "selection": {"reused_development": "cfqa-v2", "fresh_test": "cfqa-v3-fresh",
                      "excluded_test_companies": sorted(excluded)},
    }
    write_json(destination / "manifest.json", manifest)
    print(json.dumps({"reports": len(manifest["reports"]), "pages": len(pages),
                      "questions": manifest["questions"], "companies": {k: len(v) for k, v in companies.items()}}))


if __name__ == "__main__":
    main()
