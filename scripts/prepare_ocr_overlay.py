"""Package a completed local OCR run without altering original archive text."""

import argparse
import hashlib
import json
import re

from ragrag.archive import ReportArchive
from ragrag.artifacts import write_json, write_jsonl
from ragrag.prepare import parse_report
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    ocr = ROOT / args.ocr
    receipt = json.loads((ROOT / args.pdf_receipt).read_text(encoding="utf-8"))
    commitment = json.loads((ocr / "commitment.json").read_text(encoding="utf-8"))
    summary = json.loads((ocr / "summary.json").read_text(encoding="utf-8"))
    if summary["errors"]:
        raise ValueError("The OCR run contains page failures")
    images = commitment["image_source_manifest"]
    if images["pdf_sha256"] != receipt["sha256"]:
        raise ValueError("Rendered pages belong to another PDF")
    if set(images["pages"]) != {str(number) for number in range(1, receipt["pages"] + 1)}:
        raise ValueError("The PDF render inventory is incomplete")
    archive = ReportArchive()
    try:
        metadata = archive.reports[receipt["report_id"]]
        _, original = parse_report(archive.archive.read(archive.members[receipt["report_id"]]), metadata)
    finally:
        archive.close()
    pages, flagged, page_hashes = [], [], {}
    for number in range(1, receipt["pages"] + 1):
        path = ocr / args.variant / f"page-{number}.json"
        blob = path.read_bytes()
        page_hashes[str(number)] = hashlib.sha256(blob).hexdigest()
        page = json.loads(blob)
        if page["page"] != number or page.get("error"):
            raise ValueError("OCR page identity or extraction failed")
        bad_numbers = sorted({
            token for line in page["lines"] for token in re.findall(r"[+\-−]?\d[\d,.]*\d", line["text"])
            if "," in token and not re.fullmatch(r"[+\-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", token)
        })
        if bad_numbers:
            flagged.append({"page": number, "malformed_grouped_numbers": bad_numbers})
        extraction = {
            "method": "ocr", "engine": "rapidocr", "versions": commitment["versions"],
            "variant": args.variant, "pdf_sha256": receipt["sha256"],
            "image_sha256": images["pages"][str(number)]["sha256"],
            "ocr_receipt_sha256": page_hashes[str(number)], "numeric_cells_independently_verified": False,
            "malformed_grouped_numbers": bad_numbers, "layout": args.layout,
        }
        pages.append({**metadata, "page": number, "page_id": f"{metadata['report_id']}:{number}",
                      "extraction": extraction,
                      "rows": [{"type": "text", "text": line["text"], "bbox": line["bbox"],
                                "ocr_score_mean": line["confidence_mean"], "ocr_segments": line["words"]}
                               for line in page["lines"]]})
    write_jsonl(output / "pages.jsonl", pages)
    manifest = {
        "version": "ocr-overlay-v1", "report_id": receipt["report_id"], "pages_file": "pages.jsonl",
        "original_text_sha256": original["sha256"],
        "pages_sha256": hashlib.sha256((output / "pages.jsonl").read_bytes()).hexdigest(),
        "source_pdf": {"url": receipt["resolved_url"], "sha256": receipt["sha256"],
                       "physical_pages": receipt["pages"]},
        "ocr_run": str(ocr.relative_to(ROOT)), "variant": args.variant,
        "layout": args.layout,
        "ocr_page_receipt_hashes": page_hashes,
        "page_numbering": "One-based physical PDF pages, independent of printed footer numbers.",
        "boundary": "Spatial OCR lines with retained coordinates. No inferred table columns, no repaired "
                    "numeric strings, no human accuracy claim. Financial calculator rejects unverified OCR.",
    }
    write_json(output / "manifest.json", manifest)
    write_json(output / "quality.json", {"pages": len(pages), "flagged_pages": flagged,
                                        "characters": sum(len(row["text"]) for p in pages for row in p["rows"])})
    print(json.dumps({"report": receipt["report_id"], "pages": len(pages), "flagged_pages": len(flagged)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--ocr", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--pdf-receipt", required=True)
    parser.add_argument("--layout", choices=["plain", "coordinates"], default="plain")
    run(parser.parse_args())
