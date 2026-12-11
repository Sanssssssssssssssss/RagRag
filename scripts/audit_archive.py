"""Bounded parallel audit of the downloaded report archive without extracting files."""

import argparse
import hashlib
import json
import logging
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from ragrag.artifacts import fingerprint, write_json, write_jsonl
from ragrag.cleaning import build_chunks, normalize
from ragrag.prepare import archive_name, parse_report, report_metadata
from ragrag.settings import ROOT
from ragrag.table_context import annotate_table_context, inherited_sources

_ARCHIVE = None


def initialize_worker(path):
    global _ARCHIVE
    _ARCHIVE = zipfile.ZipFile(path)
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)


def audit_report(item):
    started = time.perf_counter()
    name, metadata = item["archive_name"], item["metadata"]
    blob = _ARCHIVE.read(name)
    pages, parsing = parse_report(blob, metadata)
    chunks, cleaning = build_chunks(pages, {
        "clean": True, "chunk_chars": 800, "overlap": 120, "preserve_numeric_tokens": True})
    annotated, tables = annotate_table_context(pages)
    groups = defaultdict(list)
    for page in pages:
        text = "\n".join(normalize(row["text"]) for row in page["rows"]
                         if row["type"] not in {"页眉", "页脚"} and normalize(row["text"]))
        if text:
            groups[fingerprint(text)].append(page["page_id"])
    duplicate_groups = [group for group in groups.values() if len(group) > 1]
    row_types = Counter(row["type"] for page in pages for row in page["rows"])
    return {
        "archive_member": name,
        "report_id": metadata["report_id"], "stock_code": metadata["stock_code"], "year": metadata["year"],
        "source_sha256": hashlib.sha256(blob).hexdigest(), "source_bytes": len(blob),
        "pages": len(pages), "rows": sum(row_types.values()), "row_types": dict(row_types),
        "parse_error_count": len(parsing["parse_error_lines"]),
        "parse_error_line_examples": parsing["parse_error_lines"][:20],
        "source_empty_records": len(parsing.get("empty_record_lines", [])),
        "cleaning": cleaning, "tables": tables,
        "pages_with_inherited_table_sources": sum(bool(inherited_sources(page)) for page in annotated),
        "duplicate_page_groups": duplicate_groups[:20],
        "duplicate_pages_beyond_first": sum(len(group) - 1 for group in duplicate_groups),
        "chunk_content_hash": fingerprint([(chunk.id, chunk.content) for chunk in chunks]),
        "seconds": time.perf_counter() - started,
    }


def summarize(rows, elapsed):
    successful = [row for row in rows if not row.get("error")]
    return {
        "processed_reports": len(rows), "worker_errors": len(rows) - len(successful),
        "reports_with_parse_errors": sum(row["parse_error_count"] > 0 for row in successful),
        "pages": sum(row["pages"] for row in successful), "source_rows": sum(row["rows"] for row in successful),
        "source_bytes": sum(row["source_bytes"] for row in successful),
        "chunks": sum(row["cleaning"]["chunks"] for row in successful),
        "empty_pages_after_cleaning": sum(row["cleaning"]["empty_pages_after_processing"] for row in successful),
        "repaired_numeric_boundaries": sum(row["cleaning"]["numeric_boundaries"].get("repaired_chunks", 0)
                                           for row in successful),
        "duplicate_pages_within_reports": sum(row["duplicate_pages_beyond_first"] for row in successful),
        "pages_with_inherited_table_sources": sum(row["pages_with_inherited_table_sources"] for row in successful),
        "seconds": elapsed, "reports_per_second": len(rows) / elapsed if elapsed else 0,
        "boundary": "Structural parsing and cleaning audit of pre-extracted report text; no original-PDF/OCR "
                    "visual verification, no QA labels, embeddings, or model judgments.",
    }


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    archive_path = ROOT / "data/raw/alltxt.zip"
    with zipfile.ZipFile(archive_path) as archive:
        catalog = [{"archive_name": info.filename, "metadata": metadata}
                   for info in archive.infolist() if (metadata := report_metadata(archive_name(info)))]
    catalog.sort(key=lambda item: fingerprint(["archive-audit-v1", item["archive_name"]]))
    if args.limit:
        catalog = catalog[:args.limit]
    with archive_path.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(output / "commitment.json", {
        "archive_sha256": archive_hash, "archive_bytes": archive_path.stat().st_size,
        "catalog_hash": fingerprint(catalog), "reports": len(catalog), "workers": args.workers,
        "selection": "Deterministic hash order over all report members; no question data.",
    })
    write_jsonl(output / "catalog.jsonl", catalog)
    started, results = time.perf_counter(), []
    remaining = iter(catalog)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(str(archive_path),)) as pool:
        pending = {}

        def enqueue():
            try:
                item = next(remaining)
            except StopIteration:
                return False
            pending[pool.submit(audit_report, item)] = item
            return True

        for _ in range(args.workers * 2):
            if not enqueue():
                break
        with (output / "reports.jsonl").open("w", encoding="utf-8") as receipt_stream:
            while pending:
                completed, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for future in completed:
                    item = pending.pop(future)
                    try:
                        receipt = future.result()
                    except Exception as error:
                        receipt = {"report_id": item["metadata"]["report_id"],
                                   "archive_member": item["archive_name"], "error": type(error).__name__}
                    results.append(receipt)
                    receipt_stream.write(json.dumps(receipt, ensure_ascii=False) + "\n")
                    receipt_stream.flush()
                    enqueue()
                if completed and (len(results) % 100 < len(completed) or not pending):
                    summary = summarize(results, time.perf_counter() - started)
                    write_json(output / "progress.json", summary)
                    print(json.dumps({"completed_reports": len(results), "total": len(catalog),
                                      "pages": summary["pages"], "seconds": summary["seconds"]}), flush=True)
    final = summarize(results, time.perf_counter() - started)
    write_json(output / "summary.json", final)
    print(json.dumps(final), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/longrun-20261021/archive-audit-pilot")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
