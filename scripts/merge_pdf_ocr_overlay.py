"""Replace only explicitly flagged native-text pages with provenance-bound OCR pages."""

import argparse
import hashlib
import json
import re

from ragrag.artifacts import read_jsonl, write_json, write_jsonl
from ragrag.settings import ROOT


def run(args):
    native, ocr, output = ROOT / args.native, ROOT / args.ocr, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((native / "manifest.json").read_text(encoding="utf-8"))
    native_path = (native / manifest["pages_file"]).resolve()
    if not native_path.is_relative_to(native.resolve()):
        raise ValueError("Native pages must stay within their prepared directory")
    if hashlib.sha256(native_path.read_bytes()).hexdigest() != manifest["pages_sha256"]:
        raise ValueError("Prepared native source changed")
    commitment = json.loads((ocr / "commitment.json").read_text(encoding="utf-8"))
    summary = json.loads((ocr / "summary.json").read_text(encoding="utf-8"))
    images = commitment["image_source_manifest"]
    if summary["errors"] or images["pdf_sha256"] != manifest["source_pdf"]["sha256"]:
        raise ValueError("OCR is incomplete or belongs to another source PDF")
    expected = set(manifest["pages_requiring_ocr"])
    actual = {int(number) for number in images["pages"]}
    if expected != actual:
        raise ValueError("OCR image inventory differs from the committed low-text pages")
    pages, replaced = read_jsonl(native_path), []
    for page in pages:
        number = page["page"]
        if number not in expected:
            continue
        path = ocr / args.variant / f"page-{number}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["page"] != number or data.get("error"):
            raise ValueError("OCR page identity or recognition failed")
        page["rows"] = [{"type": "text", "text": line["text"], "bbox": line["bbox"],
                         "ocr_score_mean": line["confidence_mean"], "ocr_segments": line["words"]}
                        for line in data["lines"]]
        flags = sorted({token for row in page["rows"] for token in re.findall(r"[+\-−]?\d[\d,.]*\d", row["text"])
                        if "," in token and not re.fullmatch(r"[+\-−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", token)})
        page["extraction"] = {
            "method": "ocr", "engine": "rapidocr", "versions": commitment["versions"],
            "variant": args.variant, "pdf_sha256": manifest["source_pdf"]["sha256"],
            "image_sha256": images["pages"][str(number)]["sha256"],
            "ocr_receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "numeric_cells_independently_verified": False, "layout": manifest["layout"],
            "malformed_grouped_numbers": flags,
        }
        replaced.append(number)
    if set(replaced) != expected or len(pages) != manifest["source_pdf"]["physical_pages"]:
        raise ValueError("Hybrid PDF inventory is incomplete")
    write_jsonl(output / "pages.jsonl", pages)
    write_json(output / "manifest.json", {
        **manifest, "version": "pdf-hybrid-overlay-v1", "pages_file": "pages.jsonl",
        "pages_sha256": hashlib.sha256((output / "pages.jsonl").read_bytes()).hexdigest(),
        "pages_requiring_ocr": [], "ocr_replaced_pages": replaced,
        "native_source_manifest": str((native / "manifest.json").relative_to(ROOT)),
        "ocr_source_commitment": str((ocr / "commitment.json").relative_to(ROOT)),
        "boundary": "Native PDF text with explicit OCR replacements for low-text pages. Coordinates retained; "
                    "no inferred cells, missing-value imputation or independent numeric verification.",
    })
    quality = {
        "pages": len(pages), "native_pages": len(pages) - len(replaced), "ocr_pages": len(replaced),
        "empty_extracted_pages": [page["page"] for page in pages if not page["rows"]],
        "characters": sum(len(row["text"]) for page in pages for row in page["rows"]),
    }
    write_json(output / "quality.json", quality)
    print(json.dumps(quality), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", required=True)
    parser.add_argument("--ocr", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--variant", default="det4096")
    run(parser.parse_args())
