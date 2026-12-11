"""Experimental ruled-table OCR from detected image borders, without inferred numbers."""

import argparse
import hashlib
import importlib.metadata
import json
import time

import cv2
import numpy as np
from rapidocr import RapidOCR

from ragrag.artifacts import write_json
from ragrag.ocr import spatial_lines
from ragrag.settings import ROOT


def detect_cells(image):
    """Only closed, nearly rectangular holes in a detected line network are cells."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    ink = cv2.threshold(gray, 175, 255, cv2.THRESH_BINARY_INV)[1]
    horizontal = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, width // 35), 1)))
    vertical = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, height // 70))))
    lines = cv2.morphologyEx(
        cv2.bitwise_or(horizontal, vertical), cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    contours, hierarchy = cv2.findContours(lines, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cells = []
    if hierarchy is None:
        return cells
    for contour, relations in zip(contours, hierarchy[0], strict=True):
        if relations[3] < 0:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if not (40 <= w <= width * .95 and 24 <= h <= height * .3):
            continue
        if cv2.contourArea(contour) / (w * h) < .91:
            continue
        cells.append({"network": int(relations[3]), "bbox": [x + 3, y + 3, x + w - 3, y + h - 3]})
    return sorted(cells, key=lambda cell: (cell["bbox"][1], cell["bbox"][0]))


def run(args):
    images, output = ROOT / args.images, ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    image_manifest = json.loads((images / "manifest.json").read_text(encoding="utf-8"))
    params = {
        "Global.log_level": "warning", "Global.max_side_len": 4096, "Global.text_score": .3,
        "Det.limit_side_len": 1280, "Det.limit_type": "max",
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    write_json(output / "commitment.json", {
        "image_source_manifest": image_manifest, "pages": args.pages, "params": params,
        "versions": {**{name: importlib.metadata.version(name) for name in ("rapidocr", "onnxruntime")},
                     "opencv": cv2.__version__},
        "boundary": "Experimental closed-border cell detection. Text is re-recognized from cropped original "
        "pixels; no regex number splitting, imputation, or inferred missing cells. Unruled tables are not covered. "
        "Recognition and cell/header associations remain unverified.",
    })
    engine = RapidOCR(params=params)
    summary = []
    for page in args.pages:
        info = image_manifest["pages"][str(page)]
        image_path = images / info["file"]
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError("Rendered source pixels changed")
        image = cv2.imdecode(np.frombuffer(image_path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        started = time.perf_counter()
        cells = detect_cells(image)
        for cell in cells:
            x0, y0, x1, y1 = cell["bbox"]
            crop = image[y0:y1, x0:x1]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            dark = gray < min(150, float(np.median(gray)) - 40)
            cell["dark_pixels"] = int(dark.sum())
            if cell["dark_pixels"] < 12:
                cell.update(text="", words=[], status="no_visible_ink")
                continue
            result = engine(crop, use_det=True, use_cls=False, use_rec=True)
            words = []
            if result.txts is not None:
                for index, (text, score, box) in enumerate(zip(result.txts, result.scores, result.boxes, strict=True)):
                    left, top = box.min(axis=0)
                    right, bottom = box.max(axis=0)
                    words.append({
                        "text": text, "confidence": float(score) * 100,
                        "left": float(left) + x0, "top": float(top) + y0,
                        "width": float(right - left), "height": float(bottom - top),
                        "block_num": index, "par_num": 0, "line_num": 0,
                    })
            cell.update(text="\n".join(line["text"] for line in spatial_lines(words)), words=words,
                        status="recognized" if words else "ink_without_recognized_text")
        receipt = {
            "page": page, "seconds": time.perf_counter() - started, "cells": len(cells),
            "nonempty_cells": sum(bool(cell["text"]) for cell in cells),
            "ink_without_text": sum(cell["status"] == "ink_without_recognized_text" for cell in cells),
        }
        write_json(output / f"page-{page}.json", {**receipt, "source_image": info, "cell_results": cells})
        summary.append(receipt)
        write_json(output / "progress.json", summary)
        print(json.dumps(receipt), flush=True)
    write_json(output / "summary.json", {"pages": len(summary), "results": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--pages", nargs="+", type=int, required=True)
    run(parser.parse_args())
