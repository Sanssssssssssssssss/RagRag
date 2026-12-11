"""Render a public source PDF into immutable OCR inputs with page hashes."""

import argparse
import hashlib
import json

import pymupdf

from ragrag.artifacts import write_json
from ragrag.settings import ROOT


def run(args):
    pdf = ROOT / args.pdf
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    pages = {}
    with pymupdf.open(pdf) as document:
        physical_pages = len(document)
        selected = set(args.pages or range(1, len(document) + 1))
        if any(number < 1 or number > len(document) for number in selected):
            raise ValueError("Selected PDF page is outside the document")
        for number, page in enumerate(document, 1):
            if number not in selected:
                continue
            path = output / f"page-{number}-{args.dpi}dpi.png"
            page.get_pixmap(dpi=args.dpi).save(path)
            pages[number] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            if number % 30 == 0 or number == len(document):
                print(json.dumps({"rendered": len(pages), "total_selected": len(selected),
                                  "physical_page": number}), flush=True)
    write_json(output / "manifest.json", {
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "dpi": args.dpi, "pages": pages,
        "pymupdf_version": pymupdf.VersionBind, "page_numbering": "One-based physical PDF pages.",
        "physical_pages": physical_pages, "selected_pages": sorted(selected),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--pages", nargs="+", type=int)
    run(parser.parse_args())
