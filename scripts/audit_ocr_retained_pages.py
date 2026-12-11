"""Compare full OCR with readable original pages that selective recovery retains."""

import argparse
import hashlib
import json
import re
from collections import Counter

import numpy as np

from ragrag.archive import ReportArchive
from ragrag.artifacts import write_json
from ragrag.prepare import parse_report
from ragrag.recovered_sources import RecoveredSources
from ragrag.settings import ROOT

HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
NUMBERS = re.compile(r"(?<![\d.])[-−]?\d[\d,]*\.?\d*(?:[%％])?(?![\d.])")


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve earlier source audits")
    archive = ReportArchive()
    rows, receipts = [], []
    try:
        for relative in args.ocr_manifests:
            manifest = ROOT / relative
            recovery = RecoveredSources([manifest])
            if len(recovery.reports) != 1:
                raise ValueError("Each manifest must identify exactly one report")
            rid = next(iter(recovery.reports))
            if any(item["report_id"] == rid for item in receipts):
                raise ValueError("OCR report identities must be distinct")
            metadata = archive.reports[rid]
            original, audit = parse_report(archive.archive.read(archive.members[rid]), metadata)
            if audit["parse_error_lines"]:
                raise ValueError("Original archive records are malformed")
            recognized, source = recovery.read(rid, audit["sha256"], metadata, original_pages=original)
            if [p["page_id"] for p in original] != [p["page_id"] for p in recognized]:
                raise ValueError("Physical page inventories differ")
            receipts.append({
                "report_id": rid, "manifest": relative, "original_sha256": audit["sha256"],
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                "pdf_sha256": source["source_pdf"]["sha256"],
            })
            for old, new in zip(original, recognized, strict=True):
                text = "\n".join(row["text"] for row in old["rows"] if row["type"] not in {"页眉", "页脚"})
                if re.search(r"\(cid:\d+\)", text):
                    continue
                if new["extraction"]["method"] != "ocr":
                    raise ValueError("This audit compares full OCR, not the selective retained overlay")
                seen = "\n".join(row["text"] for row in new["rows"])
                original_han, ocr_han = Counter(HAN.findall(text)), Counter(HAN.findall(seen))
                original_numbers = {value for value in NUMBERS.findall(text)
                                    if sum(c.isdigit() for c in value) >= 2}
                ocr_numbers = set(NUMBERS.findall(seen))
                missing_numbers = sorted(original_numbers - ocr_numbers)
                row = {
                    "report_id": rid, "page_id": old["page_id"], "original_han_characters": sum(original_han.values()),
                    "ocr_han_characters": sum(ocr_han.values()), "original_numeric_tokens": len(original_numbers),
                    "matched_han_characters": sum((original_han & ocr_han).values()),
                    "matched_numeric_tokens": len(original_numbers & ocr_numbers),
                    "missing_original_numeric_tokens": missing_numbers,
                    "original_text": text, "ocr_text": seen,
                }
                row["han_multiset_recall"] = (row["matched_han_characters"] / sum(original_han.values())
                                              if original_han else None)
                row["literal_numeric_token_recall"] = (
                    row["matched_numeric_tokens"] / len(original_numbers) if original_numbers else None)
                rows.append(row)
    finally:
        archive.close()
    summary = {}
    for rid in sorted({source["report_id"] for source in receipts}):
        selected = [row for row in rows if row["report_id"] == rid]
        substantial = [row for row in selected if row["original_han_characters"] >= 100]
        numeric = [row for row in selected if row["original_numeric_tokens"] >= 5]
        summary[rid] = {"retained_original_pages": len(selected), "substantial_text_pages": len(substantial),
                        "numeric_pages": len(numeric)}
        for label, subset, key in (
            ("han_multiset_recall", substantial, "han_multiset_recall"),
            ("literal_numeric_token_recall", numeric, "literal_numeric_token_recall"),
        ):
            values = [row[key] for row in subset]
            summary[rid][label] = (dict(zip(("min", "p10", "median"),
                                                   map(float, np.percentile(values, [0, 10, 50])), strict=True))
                                           if values else None)
    write_json(output, {
        "sources": receipts, "summary": summary, "pages": rows,
        "boundary": "Only pages with no original-body CID placeholders. Original extraction is an imperfect "
                    "reference, not verified transcription. Han multiset recall ignores order and alignment; "
                    "literal numeric matching is sensitive to punctuation, missing table columns and concatenation. "
                    "These diagnostics flag pages for image inspection and do not estimate OCR factual accuracy. "
                    "Selective recovery retains these original pages; this audit makes no replacements.",
    })
    print(json.dumps({"checked_original_pages": len(rows), "reports": summary}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ocr-manifests", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
