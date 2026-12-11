"""Controlled local OCR recovery with immutable PDF and language-model hashes."""

import argparse
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

import pymupdf

from ragrag.artifacts import write_json
from ragrag.ocr import recognize
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    executable = shutil.which("tesseract")
    if not executable:
        raise RuntimeError("Local Tesseract executable is unavailable")
    pdf = ROOT / args.pdf
    variants = args.variants.split(",")
    psms = [int(value) for value in args.psms.split(",")]
    model_hashes = {}
    for variant in variants:
        directory = ROOT / ".cache/ocr-tessdata" / variant
        model_hashes[variant] = {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("chi_sim.traineddata", "eng.traineddata")}
    jobs = []
    with pymupdf.open(pdf) as document:
        pages = list(range(1, len(document) + 1)) if args.pages == "all" else [
            int(value) for value in args.pages.split(",")]
        for page_number in pages:
            image = output / f"page-{page_number}-{args.dpi}dpi.png"
            document[page_number - 1].get_pixmap(dpi=args.dpi).save(image)
            jobs.extend((page_number, variant, psm, image) for variant in variants for psm in psms)
    write_json(output / "commitment.json", {
        "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(), "pages": pages, "dpi": args.dpi,
        "model_hashes": model_hashes, "psms": psms, "language": "chi_sim+eng",
        "workers": args.workers, "engine": executable, "pymupdf_version": pymupdf.VersionBind,
        "boundary": "OCR candidate outputs. Preserve raw TSV, coordinates, and uncertainty; no automatic numeric verification.",
    })

    def process(item):
        page, variant, psm, image = item
        label = f"{variant}-psm{psm}"
        directory = output / label
        directory.mkdir(exist_ok=True)
        try:
            result = recognize(image, executable=executable, tessdata=ROOT / ".cache/ocr-tessdata" / variant,
                               psm=psm)
            (directory / f"page-{page}.tsv").write_text(result.pop("tsv"), encoding="utf-8")
            write_json(directory / f"page-{page}.json", {"page": page, "variant": label, **result})
            return {"page": page, "variant": label, "words": result["words"], "seconds": result["seconds"],
                    "characters": sum(len(line["text"]) for line in result["lines"])}
        except Exception as error:
            row = {"page": page, "variant": label, "error": type(error).__name__}
            write_json(directory / f"page-{page}.json", row)
            return row

    receipts = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process, job) for job in jobs]
        for number, future in enumerate(as_completed(futures), 1):
            receipts.append(future.result())
            write_json(output / "progress.json", receipts)
            if number % 4 == 0 or number == len(jobs):
                print(json.dumps({"ocr_pages": number, "total": len(jobs)}), flush=True)
    write_json(output / "summary.json", {"jobs": len(jobs), "errors": sum("error" in r for r in receipts),
                                        "receipts": receipts})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pages", default="8,10,100,180")
    parser.add_argument("--variants", default="fast,best")
    parser.add_argument("--psms", default="3,6")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--workers", type=int, default=2)
    run(parser.parse_args())
