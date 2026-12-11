"""Isolated RapidOCR comparison over the same rendered PDF pages as Tesseract."""

import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path

import rapidocr
from rapidocr import RapidOCR

from ragrag.artifacts import write_json
from ragrag.ocr import spatial_lines
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    images = sorted((ROOT / args.images).glob("*-300dpi.png"))
    if not images:
        raise ValueError("No rendered pages found")
    package = Path(rapidocr.__file__).parent
    image_manifest = ROOT / args.images / "manifest.json"
    shared = {
        "Global.log_level": "warning", "Global.max_side_len": 4096, "Global.text_score": .3,
        "EngineConfig.onnxruntime.intra_op_num_threads": 2,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    variants = {f"det{size}": {**shared, "Det.limit_side_len": size, "Det.limit_type": args.limit_type}
                for size in [int(value) for value in args.det_sizes.split(",")]}
    write_json(output / "commitment.json", {
        "versions": {name: importlib.metadata.version(name) for name in ("rapidocr", "onnxruntime", "numpy")},
        "images": {str(image.relative_to(ROOT)): hashlib.sha256(image.read_bytes()).hexdigest() for image in images},
        "variants": variants, "config_sha256": hashlib.sha256((package / "config.yaml").read_bytes()).hexdigest(),
        "image_source_manifest": json.loads(image_manifest.read_text(encoding="utf-8")) if image_manifest.exists() else None,
        "boundary": "Isolated local OCR evaluation; no RAG model or main runtime dependency changes. "
                    "Models load lazily: first-page elapsed time includes model initialization.",
    })
    receipts = []
    for label, params in variants.items():
        started = time.perf_counter()
        engine = RapidOCR(params=params)
        startup = time.perf_counter() - started
        directory = output / label
        directory.mkdir()
        for image in images:
            page = int(image.name.split("-")[1])
            started = time.perf_counter()
            try:
                result = engine(image)
                words, detections = [], []
                if result.txts is not None:
                    for number, (text, score, box) in enumerate(zip(result.txts, result.scores, result.boxes, strict=True)):
                        left, top = box.min(axis=0)
                        right, bottom = box.max(axis=0)
                        detections.append({"text": text, "score": float(score), "quadrilateral": box.tolist()})
                        words.append({"text": text, "confidence": float(score) * 100,
                                      "left": float(left), "top": float(top), "width": float(right - left),
                                      "height": float(bottom - top), "block_num": number, "par_num": 0, "line_num": 0})
                lines = spatial_lines(words)
                receipt = {"page": page, "variant": label, "seconds": time.perf_counter() - started,
                           "segments": len(words), "characters": sum(len(line["text"]) for line in lines),
                           "engine_constructor_seconds": startup}
                write_json(directory / f"page-{page}.json", {
                    **receipt, "detections": detections, "lines": lines,
                    "confidence_boundary": "Engine score, not independently verified factual accuracy.",
                })
            except Exception as error:
                receipt = {"page": page, "variant": label, "error": type(error).__name__}
                write_json(directory / f"page-{page}.json", receipt)
            receipts.append(receipt)
            write_json(output / "progress.json", receipts)
            print(json.dumps(receipt), flush=True)
        del engine
    write_json(output / "model-hashes.json", {
        str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (package / "models").rglob("*.onnx")})
    write_json(output / "summary.json", {"jobs": len(receipts), "errors": sum("error" in r for r in receipts),
                                        "receipts": receipts})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="runs/longrun-20261021/ocr-pilot-v1")
    parser.add_argument("--output", required=True)
    parser.add_argument("--det-sizes", default="736,1280")
    parser.add_argument("--limit-type", choices=["min", "max"], default="min")
    run(parser.parse_args())
