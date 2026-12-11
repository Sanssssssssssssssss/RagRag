"""Conservative re-segmentation of merged OCR amounts using actual table-cell crops."""

import argparse
import hashlib
import json
import re

from ragrag.artifacts import read_jsonl, write_json, write_jsonl
from ragrag.ocr import spatial_lines
from ragrag.settings import ROOT

NUMBER = re.compile(r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def malformed(text):
    return any("," in token and not NUMBER.fullmatch(token)
               for token in re.findall(r"[+\-−]?\d[\d,.]*\d", text))


def replacement(word, cells):
    """Require independently cropped, complete cells and conservation of numeric characters."""
    if not malformed(word["text"]) or not re.fullmatch(r"[\d,.+\-−|\s]+", word["text"]):
        return None
    left, right = word["left"], word["left"] + word["width"]
    center = word["top"] + word["height"] / 2
    selected = []
    for cell in cells:
        x0, y0, x1, y1 = cell["bbox"]
        overlap = max(0, min(right, x1) - max(left, x0))
        if y0 <= center <= y1 and overlap >= .5 * (x1 - x0):
            selected.append(cell)
    selected.sort(key=lambda cell: cell["bbox"][0])
    if len(selected) < 2 or any(
        cell["status"] != "recognized" or len(cell["words"]) != 1
        or not NUMBER.fullmatch(cell["text"]) or cell["words"][0]["confidence"] < 90
        for cell in selected
    ):
        return None
    joined = "".join(cell["text"] for cell in selected)
    if re.sub(r"[\s|]", "", word["text"]) != joined:
        return None
    return selected


def run(args):
    base, source, output = ROOT / args.base, ROOT / args.cells, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    path = (base / manifest["pages_file"]).resolve()
    if not path.is_relative_to(base.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["pages_sha256"]:
        raise ValueError("Original OCR overlay changed")
    commitment = json.loads((source / "commitment.json").read_text(encoding="utf-8"))
    if commitment["image_source_manifest"]["pdf_sha256"] != manifest["source_pdf"]["sha256"]:
        raise ValueError("Cell crops belong to another source PDF")
    pages, repairs = read_jsonl(path), []
    for page in pages:
        cell_path = source / f"page-{page['page']}.json"
        if not cell_path.exists():
            continue
        data = json.loads(cell_path.read_text(encoding="utf-8"))
        if data["source_image"]["sha256"] != page["extraction"]["image_sha256"]:
            raise ValueError("Cell crops and full-page OCR used different images")
        words, changed = [], []
        for row in page["rows"]:
            for word in row["ocr_segments"]:
                cells = replacement(word, data["cell_results"])
                if cells:
                    words.extend(cell["words"][0] for cell in cells)
                    changed.append({"original": word, "cells": cells})
                else:
                    words.append(word)
        if not changed:
            continue
        page["rows"] = [
            {"type": "text", "text": line["text"], "bbox": line["bbox"],
             "ocr_score_mean": line["confidence_mean"], "ocr_segments": line["words"]}
            for line in spatial_lines(words)
        ]
        page["extraction"].update({
            "cell_resegmentation": {
                "method": "closed-grid-crop-conservation-v1",
                "receipt_sha256": hashlib.sha256(cell_path.read_bytes()).hexdigest(),
                "replaced_segments": len(changed),
            },
            "malformed_grouped_numbers": sorted({
                token for row in page["rows"] for token in re.findall(r"[+\-−]?\d[\d,.]*\d", row["text"])
                if "," in token and not NUMBER.fullmatch(token)
            }),
        })
        repairs.append({"page": page["page"], "changes": changed})
    write_jsonl(output / "pages.jsonl", pages)
    write_json(output / "manifest.json", {
        **manifest, "version": "ocr-cell-resegmentation-v1", "pages_file": "pages.jsonl",
        "pages_sha256": hashlib.sha256((output / "pages.jsonl").read_bytes()).hexdigest(),
        "parent_overlay": str((base / "manifest.json").relative_to(ROOT)),
        "cell_source": str(source.relative_to(ROOT)),
        "boundary": "Experimental replacement of malformed merged numbers only when closed image borders, "
        "independent cell OCR and exact character conservation agree. Other source text is retained. "
        "No independent numeric or column verification, and no support for unruled tables.",
    })
    write_json(output / "repairs.json", repairs)
    write_json(output / "summary.json", {
        "pages": len(pages), "changed_pages": [row["page"] for row in repairs],
        "replaced_segments": sum(len(row["changes"]) for row in repairs),
        "boundary": "Segmentation repair is not a factual verification of the source values.",
    })
    print(json.dumps({"changed_pages": [row["page"] for row in repairs],
                      "replaced_segments": sum(len(row["changes"]) for row in repairs)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--cells", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
