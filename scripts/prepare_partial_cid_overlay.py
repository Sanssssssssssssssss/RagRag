"""Restore exactly the original CID pages from a partial, provenance-bound OCR run."""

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

CID = re.compile(r"\(cid:\d+\)")


def run(args):
    output, ocr = ROOT / args.output, ROOT / args.ocr
    if output.exists():
        raise FileExistsError("Preserve previous source overlays")
    receipt_path = ROOT / args.pdf_receipt
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    pdf = receipt_path.with_name("original.pdf")
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != receipt["sha256"]:
        raise ValueError("Original PDF differs from its download receipt")
    commitment = json.loads((ocr / "commitment.json").read_text(encoding="utf-8"))
    summary = json.loads((ocr / "summary.json").read_text(encoding="utf-8"))
    images = commitment["image_source_manifest"]
    if summary["errors"] or images["pdf_sha256"] != receipt["sha256"]:
        raise ValueError("OCR failed or refers to another PDF")
    archive = ReportArchive()
    try:
        rid = receipt["report_id"]
        metadata = archive.reports[rid]
        original, audit = parse_report(archive.archive.read(archive.members[rid]), metadata)
        if audit["parse_error_lines"] or len(original) != receipt["pages"]:
            raise ValueError("Original records and downloaded physical pages differ")
        selected = {
            page["page"] for page in original
            if any(CID.search(row["text"]) for row in page["rows"] if row["type"] not in {"页眉", "页脚"})
        }
        if not selected or selected != {int(number) for number in images["pages"]}:
            raise ValueError("Partial OCR must cover exactly the original body CID pages")
        if images["physical_pages"] != len(original):
            raise ValueError("Rendered physical-page count changed")
        verified_images = {}
        for relative, expected in commitment["images"].items():
            path = (ROOT / relative).resolve()
            if not path.is_relative_to(ROOT.resolve()):
                raise ValueError("Rendered images must stay inside the workspace")
            number = int(path.name.split("-")[1])
            if number in verified_images or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Rendered image changed or has a duplicate physical page")
            verified_images[number] = expected
        if verified_images != {int(number): image["sha256"] for number, image in images["pages"].items()}:
            raise ValueError("OCR inputs differ from their render inventory")
        if {row["page"] for row in summary["receipts"] if row["variant"] == args.variant} != selected:
            raise ValueError("Selected OCR variant did not finish every affected page")
        pages, page_hashes = copy.deepcopy(original), {}
        for page in pages:
            number = page["page"]
            if number not in selected:
                page["extraction"] = {
                    "method": "archive_text", "layout": "plain", "pdf_sha256": receipt["sha256"],
                    "original_text_sha256": audit["sha256"],
                }
                continue
            path = ocr / args.variant / f"page-{number}.json"
            blob = path.read_bytes()
            data = json.loads(blob)
            if data["page"] != number or data.get("error") or data["variant"] != args.variant:
                raise ValueError("OCR page or variant identity changed")
            page_hashes[str(number)] = hashlib.sha256(blob).hexdigest()
            page["rows"] = [
                {"type": "text", "text": line["text"], "bbox": line["bbox"],
                 "ocr_score_mean": line["confidence_mean"], "ocr_segments": line["words"]}
                for line in data["lines"]
            ]
            page["extraction"] = {
                "method": "ocr", "layout": "coordinates", "engine": "rapidocr",
                "versions": commitment["versions"], "variant": args.variant,
                "pdf_sha256": receipt["sha256"], "image_sha256": verified_images[number],
                "ocr_receipt_sha256": page_hashes[str(number)],
                "numeric_cells_independently_verified": False,
            }
        output.mkdir(parents=True, exist_ok=False)
        write_jsonl(output / "pages.jsonl", pages)
        write_json(output / "manifest.json", {
            "version": "partial-cid-ocr-overlay-v1", "report_id": rid, "layout": "mixed",
            "pages_file": "pages.jsonl", "original_text_sha256": audit["sha256"],
            "pages_sha256": hashlib.sha256((output / "pages.jsonl").read_bytes()).hexdigest(),
            "source_pdf": {"url": receipt["resolved_url"], "sha256": receipt["sha256"],
                           "physical_pages": len(pages)},
            "selection_policy": "original-body-contains-unmapped-cid-v1",
            "replaced_pages": [f"{rid}:{number}" for number in sorted(selected)],
            "ocr_page_receipt_hashes": page_hashes,
            "ocr_source_commitment": str((ocr / "commitment.json").relative_to(ROOT)),
            "boundary": "Only CID pages were rendered and recognized. All other original rows are preserved. "
                        "OCR completion and provenance do not verify recognized facts or numeric cells.",
        })
        RecoveredSources([output / "manifest.json"]).read(
            rid, audit["sha256"], metadata, original_pages=original)
        result = {"report_id": rid, "pages": len(pages), "replaced_pages": len(selected),
                  "retained_pages": len(pages) - len(selected), "ocr_input_pages": sorted(selected)}
        write_json(output / "summary.json", result)
        print(json.dumps(result), flush=True)
    finally:
        archive.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr", required=True)
    parser.add_argument("--pdf-receipt", required=True)
    parser.add_argument("--variant", default="det4096")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
