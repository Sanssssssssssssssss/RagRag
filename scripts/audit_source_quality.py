"""Audit page availability, including source-empty reports hidden by parse success."""

import argparse
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

from ragrag.artifacts import fingerprint, write_json, write_jsonl
from ragrag.prepare import archive_name, parse_report, report_metadata
from ragrag.settings import ROOT
from ragrag.source_quality import report_quality

_ARCHIVE = None


def initialize(path):
    global _ARCHIVE
    _ARCHIVE = zipfile.ZipFile(path)


def check(item):
    try:
        pages, audit = parse_report(_ARCHIVE.read(item["member"]), item["metadata"])
        return {"report_id": item["metadata"]["report_id"], "source_sha256": audit["sha256"],
                "parse_error_count": len(audit["parse_error_lines"]), **report_quality(pages)}
    except Exception as error:
        return {"report_id": item["metadata"]["report_id"], "error": type(error).__name__}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    path = ROOT / "data/raw/alltxt.zip"
    with zipfile.ZipFile(path) as archive:
        catalog = [{"member": info.filename, "metadata": metadata}
                   for info in archive.infolist() if (metadata := report_metadata(archive_name(info)))]
        identity = fingerprint([[info.filename, info.CRC, info.file_size] for info in archive.infolist()
                                if report_metadata(archive_name(info))])
    write_json(output / "commitment.json", {"archive_identity": identity, "reports": len(catalog),
                                           "selection": "All reports; no QA labels."})
    started, results = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(str(path),)) as pool:
        for start in range(0, len(catalog), 192):
            results.extend(pool.map(check, catalog[start:start + 192], chunksize=8))
            write_jsonl(output / "reports.jsonl", results)
            print(json.dumps({"processed": len(results), "total": len(catalog)}), flush=True)
    successful = [row for row in results if not row.get("error")]
    summary = {
        "reports": len(results), "errors": len(results) - len(successful),
        "all_content_missing": [row["report_id"] for row in successful if row["all_content_missing"]],
        **{key: sum(len(row[key]) for row in successful)
           for key in ("empty_source_pages", "header_footer_only_pages",
                       "missing_physical_pages_before_last", "replacement_character_pages")},
        "seconds": time.perf_counter() - started,
    }
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
