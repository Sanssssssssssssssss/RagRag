"""Replace only archive pages containing unresolved PDF character IDs."""

import argparse
import copy
import hashlib
import json
import re

from ragrag.archive import ReportArchive
from ragrag.artifacts import write_json, write_jsonl
from ragrag.prepare import parse_report
from ragrag.recovered_sources import RecoveredSources
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    recovered = RecoveredSources([ROOT / args.ocr_manifest])
    if len(recovered.reports) != 1:
        raise ValueError("Choose one complete OCR report")
    rid = next(iter(recovered.reports))
    archive = ReportArchive()
    try:
        metadata = archive.reports[rid]
        original, audit = parse_report(archive.archive.read(archive.members[rid]), metadata)
        if audit["parse_error_lines"]:
            raise ValueError("Cannot selectively restore malformed archive records")
        replacements, parent = recovered.read(rid, audit["sha256"], metadata, original_pages=original)
        if [page["page_id"] for page in original] != [page["page_id"] for page in replacements]:
            raise ValueError("Original and OCR physical-page inventories differ")
        pages, decisions = [], []
        for old, new in zip(original, replacements, strict=True):
            cid_count = sum(len(re.findall(r"\(cid:\d+\)", row["text"])) for row in old["rows"]
                            if row["type"] not in {"页眉", "页脚"})
            if cid_count:
                if new["extraction"]["method"] != "ocr":
                    raise ValueError("CID recovery requires OCR; a nonempty native layer may still be garbled")
                pages.append(new)
                decisions.append({"page_id": old["page_id"], "original_cid_count": cid_count})
            else:
                retained = copy.deepcopy(old)
                retained["extraction"] = {
                    "method": "archive_text", "layout": "plain",
                    "pdf_sha256": parent["source_pdf"]["sha256"], "original_text_sha256": audit["sha256"],
                }
                pages.append(retained)
        write_jsonl(output / "pages.jsonl", pages)
        write_json(output / "manifest.json", {
            **parent, "version": "selective-cid-ocr-overlay-v1", "layout": "mixed", "pages_file": "pages.jsonl",
            "pages_sha256": hashlib.sha256((output / "pages.jsonl").read_bytes()).hexdigest(),
            "selection_policy": "original-body-contains-unmapped-cid-v1",
            "parent_manifest": args.ocr_manifest,
            "replaced_pages": [page["page_id"] for page in decisions],
            "boundary": "Only original pages with literal CID placeholders use OCR. Other rows are preserved "
                        "and verified against original bytes by the loader. OCR completion is not correctness; "
                        "OCR values remain excluded from verified Decimal calculations.",
        })
        RecoveredSources([output / "manifest.json"]).read(
            rid, audit["sha256"], metadata, original_pages=original)
        write_json(output / "summary.json", {
            "report_id": rid, "pages": len(pages), "replaced_pages": len(decisions),
            "retained_pages": len(pages) - len(decisions), "decisions": decisions,
        })
        print(json.dumps({"report_id": rid, "replaced": len(decisions),
                          "retained": len(pages) - len(decisions)}), flush=True)
    finally:
        archive.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr-manifest", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
