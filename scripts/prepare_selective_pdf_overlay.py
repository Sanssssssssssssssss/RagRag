"""Preserve original rows except pages with source-only evidence of extraction loss."""

import argparse
import copy
import hashlib
import json
from collections import Counter

from ragrag.archive import ReportArchive
from ragrag.artifacts import write_json, write_jsonl
from ragrag.recovered_sources import RecoveredSources
from ragrag.settings import ROOT
from ragrag.source_repair import page_repair_reasons


def run(args):
    output, native = ROOT / args.output, ROOT / args.native
    output.mkdir(parents=True, exist_ok=False)
    selection = json.loads((ROOT / args.selection).read_text(encoding="utf-8"))
    paths = sorted(native.glob("*/manifest.json"))
    recovered = RecoveredSources(paths)
    expected = {row["report_id"]: row["sha256"] for row in selection["reports"]}
    if recovered.reports.keys() != expected.keys():
        raise ValueError("Native report selection differs from the frozen source selection")
    archive, details, summaries = ReportArchive(), [], []
    try:
        for rid, original_hash in expected.items():
            original_pages, audit = archive.read(rid)
            if audit["sha256"] != original_hash:
                raise ValueError("Original archive source changed")
            native_pages, parent = recovered.read(rid, original_hash, archive.reports[rid])
            if [page["page_id"] for page in original_pages] != [page["page_id"] for page in native_pages]:
                raise ValueError("Selective repair requires identical physical page inventories")
            pages, changed = [], []
            for original, replacement in zip(original_pages, native_pages, strict=True):
                if replacement["extraction"]["method"] != "pdf_native":
                    raise ValueError("Selective native repair cannot silently promote OCR")
                reasons = page_repair_reasons(
                    original, replacement, include_vertical_joins=args.include_vertical_joins)
                if reasons:
                    pages.append(replacement)
                    changed.append(original["page"])
                    details.append({"report_id": rid, "page": original["page"], "reasons": reasons})
                else:
                    retained = copy.deepcopy(original)
                    retained["extraction"] = {
                        "method": "archive_text", "layout": "plain",
                        "pdf_sha256": parent["source_pdf"]["sha256"],
                        "original_text_sha256": original_hash,
                    }
                    pages.append(retained)
            directory = output / rid
            write_jsonl(directory / "pages.jsonl", pages)
            manifest = {
                **parent, "version": "selective-pdf-overlay-v2", "layout": "mixed",
                "pages_file": "pages.jsonl",
                "pages_sha256": hashlib.sha256((directory / "pages.jsonl").read_bytes()).hexdigest(),
                "selection_policy": ("source-only-body-loss-proven-numeric-join-or-reversed-prose-v3"
                                     if args.include_vertical_joins else
                                     "source-only-body-loss-proven-numeric-join-or-reversed-prose-v2"),
                "include_vertical_joins": args.include_vertical_joins,
                "replaced_pages": changed, "retained_pages": len(pages) - len(changed),
                "parent_manifest": str(recovered.reports[rid][1].with_name("manifest.json").relative_to(ROOT)),
                "boundary": "Unselected rows equal the original archive byte-derived rows. Selected pages "
                            "use original PDF words and coordinates; no inferred digits or answer labels. "
                            "Native text correctness and source-quality thresholds still require review.",
            }
            write_json(directory / "manifest.json", manifest)
            # Exercise the same hash, metadata and exact-retained-row checks as the public loader.
            RecoveredSources([directory / "manifest.json"]).read(
                rid, original_hash, archive.reports[rid], original_pages=original_pages)
            result = {"report_id": rid, "pages": len(pages), "replaced_pages": changed,
                      "retained_pages": len(pages) - len(changed)}
            summaries.append(result)
            print(json.dumps(result), flush=True)
    finally:
        archive.close()
    write_jsonl(output / "decisions.jsonl", details)
    write_json(output / "summary.json", {
        "selection": selection, "reports": summaries, "total_pages": sum(r["pages"] for r in summaries),
        "replaced_pages": len(details), "reason_counts": dict(Counter(
            reason["reason"] for row in details for reason in row["reasons"])),
        "boundary": "Source-only diagnostic policy, not a measured accuracy rate.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--include-vertical-joins", action="store_true")
    run(parser.parse_args())
