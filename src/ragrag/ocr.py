"""Local Tesseract receipts with word coordinates; OCR is not verified source text."""

import csv
import io
import math
import os
import re
import subprocess
import time

import numpy as np


def parse_words(tsv):
    words = []
    for row in csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE):
        text = (row.get("text") or "").strip()
        if row.get("level") != "5" or not text:
            continue
        words.append({
            "text": text, "confidence": float(row["conf"]),
            **{key: int(row[key]) for key in ("left", "top", "width", "height", "block_num", "par_num", "line_num")},
        })
    return words


def spatial_lines(words):
    """Group overlapping vertical word centers to retain table rows across OCR blocks."""
    groups = []
    for word in sorted(words, key=lambda row: (row["top"] + row["height"] / 2, row["left"])):
        center = word["top"] + word["height"] / 2
        matching = [
            group for group in groups[-5:]
            if abs(center - np.median([w["top"] + w["height"] / 2 for w in group]))
            <= .45 * min(word["height"], np.median([w["height"] for w in group]))
        ]
        if matching:
            matching[-1].append(word)
        else:
            groups.append([word])
    lines = []
    for group in groups:
        group.sort(key=lambda word: word["left"])
        text = " ".join(word["text"] for word in group)
        text = re.sub(r"(?<=[\u4e00-\u9fff]) +(?=[\u4e00-\u9fff])", "", text)
        lines.append({
            "text": text, "bbox": [min(w["left"] for w in group), min(w["top"] for w in group),
                                 max(w["left"] + w["width"] for w in group),
                                 max(w["top"] + w["height"] for w in group)],
            "confidence_mean": float(np.mean([word["confidence"] for word in group])),
            "confidence_min": min(word["confidence"] for word in group), "words": group,
        })
    return lines


def positioned_row(row):
    """Expose detected positions without inventing column assignments or empty cells."""
    segments = row.get("ocr_segments", [])
    if not segments:
        return row["text"]
    pieces = []
    for segment in segments:
        left, top, width, height = (float(segment[key]) for key in ("left", "top", "width", "height"))
        if not all(math.isfinite(value) for value in (left, top, width, height)) or min(width, height) <= 0:
            raise ValueError("Invalid OCR bounding rectangle")
        pieces.append(
            f"[x={left:.0f}..{left + width:.0f},y={top:.0f}..{top + height:.0f}]{segment['text']}"
        )
    prefix = f"[frame={row['coordinate_frame']}] " if row.get("coordinate_frame") else ""
    return prefix + " | ".join(pieces)


def recognize(image_path, *, executable, tessdata, psm=3, language="chi_sim+eng", timeout=180):
    command = [str(executable), str(image_path), "stdout", "--tessdata-dir", str(tessdata),
               "-l", language, "--oem", "1", "--psm", str(psm), "-c", "tessedit_create_tsv=1"]
    started = time.perf_counter()
    response = subprocess.run(
        command, capture_output=True, timeout=timeout, check=True,
        env={**os.environ, "OMP_THREAD_LIMIT": "1"},
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    tsv = response.stdout.decode("utf-8")
    words = parse_words(tsv)
    return {
        "tsv": tsv, "lines": spatial_lines(words), "words": len(words),
        "seconds": time.perf_counter() - started,
        "stderr": response.stderr.decode("utf-8", errors="replace"),
        "confidence_boundary": "OCR confidence is an engine score, not calibrated probability or factual verification.",
    }
