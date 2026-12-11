"""Preserve characters while joining validated line wraps inside closed image cells."""

import argparse
import hashlib
import json
import re
from collections import Counter

from ragrag.artifacts import read_jsonl, write_json, write_jsonl
from ragrag.ocr import spatial_lines
from ragrag.ocr_cell_layout import join_wrapped_cells
from ragrag.settings import ROOT

NUMBER = re.compile(r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def inventory(words):
    return Counter("".join(re.sub(r"\s+", "", word["text"]) for word in words))


def run(args):
    base, crops, output = ROOT / args.base, ROOT / args.cells, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    path = (base / manifest["pages_file"]).resolve()
    if not path.is_relative_to(base.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["pages_sha256"]:
        raise ValueError("Original OCR overlay changed")
    commitment = json.loads((crops / "commitment.json").read_text(encoding="utf-8"))
    if commitment["image_source_manifest"]["pdf_sha256"] != manifest["source_pdf"]["sha256"]:
        raise ValueError("Cell crops belong to another original PDF")
    pages, receipts = read_jsonl(path), []
    for page in pages:
        cell_path = crops / f"page-{page['page']}.json"
        if not cell_path.exists():
            continue
        data = json.loads(cell_path.read_text(encoding="utf-8"))
        if data["source_image"]["sha256"] != page["extraction"]["image_sha256"]:
            raise ValueError("Crops and original OCR use different source pixels")
        if page["extraction"]["method"] != "ocr":
            raise ValueError("Only OCR pages can use this layout operation")
        original = [word for row in page["rows"] for word in row["ocr_segments"]]
        words, changes = join_wrapped_cells(original, data["cell_results"], min_confidence=args.min_confidence)
        if not changes:
            continue
        if inventory(original) != inventory(words):
            raise ValueError("OCR character inventory changed")
        page["rows"] = [
            {"type": "text", "text": line["text"], "bbox": line["bbox"],
             "ocr_score_mean": line["confidence_mean"], "ocr_segments": line["words"]}
            for line in spatial_lines(words)]
        page["extraction"].update({
            "wrapped_decimal_reassembly": {
                "method": "closed-cell-vertical-decimal-conservation-v1",
                "cell_receipt_sha256": hashlib.sha256(cell_path.read_bytes()).hexdigest(),
                "joined_cells": len(changes), "min_confidence": args.min_confidence},
            "malformed_grouped_numbers": sorted({
                token for row in page["rows"] for token in re.findall(r"[+\-−]?\d[\d,.]*\d", row["text"])
                if "," in token and not NUMBER.fullmatch(token)}),
        })
        receipts.append({"page": page["page"], "character_inventory_preserved": True, "changes": changes})
    write_jsonl(output / "pages.jsonl", pages)
    write_json(output / "manifest.json", {
        **manifest, "version": "ocr-wrapped-decimal-layout-v1", "pages_file": "pages.jsonl",
        "pages_sha256": hashlib.sha256((output / "pages.jsonl").read_bytes()).hexdigest(),
        "parent_overlay": str((base / "manifest.json").relative_to(ROOT)),
        "cell_source": str(crops.relative_to(ROOT)),
        "boundary": "Only wrapped decimal fragments within detected closed image cells are joined, requiring "
                    "independent cell-crop OCR and exact character conservation. No inferred digits or values. "
                    "This preserves layout evidence; OCR numeric accuracy and table/header relations remain unverified.",
    })
    write_json(output / "repairs.json", receipts)
    summary = {"pages": len(pages), "changed_pages": [row["page"] for row in receipts],
               "joined_cells": sum(len(row["changes"]) for row in receipts),
               "unchanged_pages": len(pages) - len(receipts)}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--cells", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--min-confidence", type=float, default=90)
    run(parser.parse_args())
