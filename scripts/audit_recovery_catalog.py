"""Verify every selected recovery against original rows and summarize source coverage."""

import argparse
import hashlib
import json
import re

from ragrag.archive import ReportArchive
from ragrag.artifacts import read_jsonl, write_json
from ragrag.prepare import parse_report
from ragrag.recovered_sources import RecoveredSources, load_recovery_catalog
from ragrag.settings import ROOT

CID = re.compile(r"\(cid:\d+\)")


def cid_count(page):
    return sum(len(CID.findall(row["text"])) for row in page["rows"] if row["type"] not in {"页眉", "页脚"})


def run(args):
    output, catalog = ROOT / args.output, ROOT / args.catalog
    if output.exists():
        raise FileExistsError("Preserve previous recovery audits")
    paths = load_recovery_catalog(catalog)
    comparison = RecoveredSources(load_recovery_catalog(ROOT / args.compare_catalog)) if args.compare_catalog else None
    if comparison and set(comparison.reports) != {
        json.loads(path.read_text(encoding="utf-8"))["report_id"] for path in paths
    }:
        raise ValueError("Compared catalogs must contain the same report identities")
    archive, rows = ReportArchive(), []
    try:
        for path in paths:
            recovered = RecoveredSources([path])
            rid = next(iter(recovered.reports))
            metadata = archive.reports[rid]
            original, source = parse_report(archive.archive.read(archive.members[rid]), metadata)
            if source["parse_error_lines"]:
                raise ValueError("Original records contain parse failures")
            pages, manifest = recovered.read(rid, source["sha256"], metadata, original_pages=original)
            if [page["page_id"] for page in pages] != [page["page_id"] for page in original]:
                raise ValueError("Recovery changed physical page sequence")
            retained = [page for page in pages if page["extraction"]["method"] == "archive_text"]
            recognized = [page for page in pages if page["extraction"]["method"] == "ocr"]
            if len(retained) + len(recognized) != len(pages):
                raise ValueError("This source audit expects selective archive/OCR sources")
            if manifest.get("selection_policy") == "original-body-contains-unmapped-cid-v1":
                if {page["page_id"] for page in original if cid_count(page)} != {
                    page["page_id"] for page in recognized
                }:
                    raise ValueError("Selective recovery modified another set of pages")
            rows.append({
                "report_id": rid, "physical_pages": len(pages), "ocr_source_pages": len(recognized),
                "retained_original_pages": len(retained),
                "original_body_cid_tokens": sum(map(cid_count, original)),
                "recovered_body_cid_tokens": sum(map(cid_count, pages)),
                "empty_ocr_pages": [page["page"] for page in recognized
                                    if not any(row["text"].strip() for row in page["rows"])],
                "manifest": str(path.relative_to(ROOT)),
                "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "original_sha256": source["sha256"], "pages_sha256": manifest["pages_sha256"],
            })
            if comparison:
                baseline, _ = comparison.read(rid, source["sha256"], metadata, original_pages=original)
                rows[-1]["changed_from_comparison_pages"] = [
                    page["page_id"] for page, prior in zip(pages, baseline, strict=True)
                    if page["rows"] != prior["rows"]
                ]
    finally:
        archive.close()
    inventory = list(read_jsonl(ROOT / args.cid_inventory))
    by_report = {row["report_id"]: row for row in inventory}
    for row in rows:
        if row["original_body_cid_tokens"] != by_report.get(row["report_id"], {}).get("cid_tokens", 0):
            raise ValueError("Original CID inventory changed")
    selected = {row["report_id"] for row in rows}
    residual = [row for row in inventory if row["report_id"] not in selected]
    result = {
        "catalog_sha256": hashlib.sha256(catalog.read_bytes()).hexdigest(),
        "reports": len(rows), "physical_pages": sum(row["physical_pages"] for row in rows),
        "ocr_source_pages": sum(row["ocr_source_pages"] for row in rows),
        "retained_original_pages": sum(row["retained_original_pages"] for row in rows),
        "replaced_original_cid_tokens": sum(row["original_body_cid_tokens"] for row in rows),
        "remaining_cid_tokens_in_selected_sources": sum(row["recovered_body_cid_tokens"] for row in rows),
        "residual_original_reports": len(residual),
        "residual_original_pages": sum(len(row["affected_pages"]) for row in residual),
        "residual_original_cid_tokens": sum(row["cid_tokens"] for row in residual),
        "sources": rows,
        "boundary": "Every selected manifest and page was checked against its original report identity, "
                    "hash and retained rows. Placeholder removal measures source coverage, not OCR accuracy. "
                    "Original files are preserved; overlays are explicit candidates. Empty image pages may "
                    "be decorative or blank. No generated-answer, numeric-cell or production acceptance.",
    }
    if args.compare_catalog:
        result["comparison_catalog_sha256"] = hashlib.sha256((ROOT / args.compare_catalog).read_bytes()).hexdigest()
        result["changed_from_comparison_pages"] = sum(
            len(row["changed_from_comparison_pages"]) for row in rows)
    write_json(output, result)
    print(json.dumps({key: value for key, value in result.items() if key not in {"sources", "boundary"}}),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", required=True)
    parser.add_argument("--cid-inventory", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--compare-catalog", help="Compare page rows against another validated source catalog")
    run(parser.parse_args())
