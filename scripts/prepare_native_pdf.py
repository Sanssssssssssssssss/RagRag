"""Re-extract a PDF text layer with positions and identify pages needing OCR."""

import argparse
import hashlib
import json
import re

import pymupdf

from ragrag.archive import ReportArchive
from ragrag.artifacts import write_json, write_jsonl
from ragrag.pdf_layout import native_rows
from ragrag.prepare import parse_report
from ragrag.settings import ROOT


def run(args):
    source, output = ROOT / args.source, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    receipt = json.loads((source / "receipt.json").read_text(encoding="utf-8"))
    pdf = source / "original.pdf"
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("Downloaded PDF changed")
    archive = ReportArchive()
    try:
        metadata = archive.reports[receipt["report_id"]]
        original_pages, original = parse_report(archive.archive.read(archive.members[receipt["report_id"]]), metadata)
    finally:
        archive.close()
    old = {page["page"]: page for page in original_pages}
    rows, diagnostics, needs_ocr = [], [], []
    with pymupdf.open(pdf) as document:
        if len(document) != receipt["pages"]:
            raise ValueError("PDF physical inventory changed")
        for number, page in enumerate(document, 1):
            extracted_rows, orientation = native_rows(page)
            count = sum(len(re.sub(r"\s+", "", row["text"])) for row in extracted_rows)
            if count < args.ocr_below_characters:
                needs_ocr.append(number)
            rows.append({
                **metadata, "page": number, "page_id": f"{metadata['report_id']}:{number}",
                "rows": extracted_rows,
                "extraction": {"method": "pdf_native", "pdf_sha256": receipt["sha256"],
                               "pymupdf_version": pymupdf.VersionBind, "layout": args.layout,
                               "orientation": orientation,
                               "numeric_cells_independently_verified": False},
            })
            old_count = sum(len(re.sub(r"\s+", "", row["text"]))
                            for row in old.get(number, {}).get("rows", []) if row["type"] not in {"页眉", "页脚"})
            diagnostics.append({"page": number, "native_characters": count, "archive_body_characters": old_count,
                                "orientation": orientation})
    write_jsonl(output / "pages.jsonl", rows)
    manifest = {
        "version": "pdf-native-overlay-v2", "report_id": receipt["report_id"], "pages_file": "pages.jsonl",
        "original_text_sha256": original["sha256"],
        "pages_sha256": hashlib.sha256((output / "pages.jsonl").read_bytes()).hexdigest(),
        "source_pdf": {"url": receipt["resolved_url"], "sha256": receipt["sha256"],
                       "physical_pages": receipt["pages"]},
        "layout": args.layout, "pages_requiring_ocr": needs_ocr,
        "boundary": "Native PDF words retain text and rectangles. No inferred table cells or repaired numbers. "
                    "Pages flagged for OCR are still incomplete until explicitly replaced in a hybrid overlay.",
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "quality.json", {
        "pages": len(rows), "pages_requiring_ocr": needs_ocr, "diagnostics": diagnostics,
        "ocr_threshold_nonspace_characters": args.ocr_below_characters,
    })
    print(json.dumps({"pages": len(rows), "ocr_pages": needs_ocr}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layout", choices=["plain", "coordinates"], default="coordinates")
    parser.add_argument("--ocr-below-characters", type=int, default=150)
    run(parser.parse_args())
