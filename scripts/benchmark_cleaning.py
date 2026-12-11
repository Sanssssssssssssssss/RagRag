"""Measure streaming report cleaning without model calls or a vector index."""

import argparse
import hashlib
import json
import logging
import time
import zipfile
from collections import Counter

from ragrag.artifacts import fingerprint, write_json
from ragrag.cleaning import build_chunks
from ragrag.experiment import code_fingerprint
from ragrag.prepare import archive_name, parse_report, report_metadata
from ragrag.settings import ROOT


def benchmark(name: str, limit: int):
    if not 1 <= limit <= 2000:
        raise ValueError("Use 1–2000 reports for one bounded cleaning batch")
    target = ROOT / "runs" / name
    target.mkdir(parents=True, exist_ok=False)
    config = {"clean": True, "chunk_chars": 800, "overlap": 120}
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    archive_path = ROOT / "data/raw/alltxt.zip"
    with archive_path.open("rb") as stream:
        archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(target / "commitment.json", {
        "source_sha256": archive_sha, "code_hash": code_fingerprint(),
        "config": config, "requested_reports": limit,
        "selection": "Unique report IDs in SHA-256 order of ['cleaning-scale-v1', report_id].",
        "scope": "ZIP decompression, parsing, cleaning, splitting and JSONL output; no API or indexing.",
    })
    with zipfile.ZipFile(target / "source.zip", "w", zipfile.ZIP_DEFLATED) as snapshot:
        for path in (ROOT / "src").rglob("*.py"):
            snapshot.write(path, path.relative_to(ROOT))
        snapshot.write(ROOT / "scripts/benchmark_cleaning.py", "scripts/benchmark_cleaning.py")
    started = time.perf_counter()
    totals, removed, receipts = Counter(), Counter(), []
    with zipfile.ZipFile(archive_path) as archive, (target / "chunks.jsonl").open("w", encoding="utf-8") as output:
        catalog = {}
        for item in archive.infolist():
            meta = report_metadata(archive_name(item))
            if meta:
                catalog[meta["report_id"]] = (item, meta)
        selected = sorted(catalog, key=lambda key: fingerprint(["cleaning-scale-v1", key]))[:limit]
        for index, report_id in enumerate(selected, 1):
            item, meta = catalog[report_id]
            before = time.perf_counter()
            pages, parse_audit = parse_report(archive.read(item), meta)
            if parse_audit["parse_error_lines"]:
                receipts.append({"report_id": report_id, "error": "parse_error", **parse_audit})
                totals["failed_reports"] += 1
                continue
            chunks, audit = build_chunks(pages, config)
            for chunk in chunks:
                output.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
            totals.update({key: audit[key] for key in (
                "pages", "chunks", "input_characters", "output_characters", "empty_pages_after_processing",
            )})
            totals["reports"] += 1
            totals["skipped_empty_records"] += len(parse_audit["empty_record_lines"])
            removed.update(audit["removed_rows"])
            receipts.append({"report_id": report_id, "seconds": time.perf_counter() - before,
                             "source_sha256": parse_audit["sha256"],
                             "empty_record_lines": parse_audit["empty_record_lines"], **audit})
            if index % 10 == 0:
                output.flush()
                print(json.dumps({"reports": index, "pages": totals["pages"],
                                  "chunks": totals["chunks"]}), flush=True)
            write_json(target / "reports.json", receipts)
    elapsed = time.perf_counter() - started
    summary = {
        **totals, "failed_reports": totals["failed_reports"], "seconds": elapsed,
        "pages_per_second": totals["pages"] / elapsed,
        "chunks_per_second": totals["chunks"] / elapsed,
        "output_bytes": (target / "chunks.jsonl").stat().st_size,
        "removed_rows": dict(removed), "api_calls": 0,
        "boundary": "Streaming cleaning only. No vector storage, retrieval or million-document capacity claim.",
    }
    write_json(target / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--reports", type=int, default=100)
    args = parser.parse_args()
    benchmark(args.name, args.reports)
