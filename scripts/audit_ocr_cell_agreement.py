"""Independent-engine diagnostic on already selected OCR cell reassemblies."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np

from ragrag.artifacts import fingerprint, write_json
from ragrag.settings import ROOT


def run(args):
    source, images, output = ROOT / args.repairs, ROOT / args.images, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    repairs = json.loads((source / "repairs.json").read_text(encoding="utf-8"))
    source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    image_manifest = json.loads((images / "manifest.json").read_text(encoding="utf-8"))
    if image_manifest["pdf_sha256"] != source_manifest["source_pdf"]["sha256"]:
        raise ValueError("Repair and rendered PDF identity differ")
    executable = shutil.which("tesseract")
    if not executable:
        raise RuntimeError("Tesseract is unavailable")
    models = ROOT / ".cache/ocr-tessdata/best"
    cells, jobs = [], []
    for page in repairs:
        info = image_manifest["pages"][str(page["page"])]
        path = images / info["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("Original rendered source changed")
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        for index, change in enumerate(page["changes"]):
            x0, y0, x1, y1 = change["cell"]["bbox"]
            cell_path = output / f"page-{page['page']}-cell-{index}.png"
            cv2.imencode(".png", image[y0:y1, x0:x1])[1].tofile(cell_path)
            cell = {"id": f"{page['page']}:{index}", "page": page["page"], "bbox": change["cell"]["bbox"],
                    "expected": change["text"], "image": cell_path.name,
                    "image_sha256": hashlib.sha256(cell_path.read_bytes()).hexdigest()}
            cells.append(cell)
            jobs.extend((cell, psm) for psm in args.psms)
    write_json(output / "commitment.json", {
        "source_repairs": args.repairs, "source_hash": fingerprint(repairs),
        "pdf_sha256": image_manifest["pdf_sha256"], "cells": cells, "psms": args.psms,
        "engine": executable,
        "engine_version": subprocess.check_output([executable, "--version"], text=True).splitlines()[0],
        "eng_model_sha256": hashlib.sha256((models / "eng.traineddata").read_bytes()).hexdigest(),
        "whitelist": "0123456789.,-+",
        "boundary": "Tesseract sees original cell pixels and a numeric-character whitelist, not the expected "
                    "value or RapidOCR text. Agreement is a diagnostic, not independent human ground truth; "
                    "disagreements are retained and do not automatically edit the source overlay.",
    })

    def recognize(job):
        cell, psm = job
        started = time.perf_counter()
        row = {"id": cell["id"], "psm": psm, "expected": cell["expected"]}
        try:
            response = subprocess.run([
                executable, str(output / cell["image"]), "stdout", "--tessdata-dir", str(models),
                "-l", "eng", "--oem", "1", "--psm", str(psm),
                "-c", "tessedit_char_whitelist=0123456789.,-+",
            ], capture_output=True, text=True, encoding="utf-8", timeout=30, check=True,
                env={**os.environ, "OMP_THREAD_LIMIT": "1"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            compact = re.sub(r"\s+", "", response.stdout)
            row.update(text=response.stdout, compact_text=compact, agrees=compact == cell["expected"])
        except Exception as error:
            row.update(error=type(error).__name__, agrees=False)
        row["seconds"] = time.perf_counter() - started
        return row

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
            for number, future in enumerate(as_completed([pool.submit(recognize, job) for job in jobs]), 1):
                row = future.result()
                results.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                if number % 50 == 0 or number == len(jobs):
                    print(json.dumps({"completed": number, "total": len(jobs)}), flush=True)
    summary = {
        "cells": len(cells), "calls": len(results), "errors": sum("error" in row for row in results),
        "agreement_by_psm": {str(psm): sum(row["agrees"] for row in results if row["psm"] == psm)
                             for psm in args.psms},
        "cells_all_modes_agree": sum(all(row["agrees"] for row in results if row["id"] == cell["id"])
                                    for cell in cells),
        "cells_any_mode_agrees": sum(any(row["agrees"] for row in results if row["id"] == cell["id"])
                                    for cell in cells),
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repairs", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--psms", nargs="+", type=int, default=[6, 11])
    parser.add_argument("--workers", type=int, default=4)
    run(parser.parse_args())
