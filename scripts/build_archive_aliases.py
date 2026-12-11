"""Build a source-bound company alias catalog without reading any QA labels."""

import argparse
import json
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

from ragrag.artifacts import fingerprint, write_json, write_jsonl
from ragrag.prepare import archive_name, parse_report, report_metadata
from ragrag.report_scope import ALIAS_POLICY_VERSION, source_aliases
from ragrag.settings import ROOT

_ARCHIVE = None


def initialize(path):
    global _ARCHIVE
    _ARCHIVE = zipfile.ZipFile(path)


def extract(item):
    try:
        pages, audit = parse_report(_ARCHIVE.read(item["member"]), item["metadata"])
        if audit["parse_error_lines"]:
            return {"report_id": item["metadata"]["report_id"], "error": "malformed_source_records"}
        return {"report_id": item["metadata"]["report_id"], "source_sha256": audit["sha256"],
                "aliases": source_aliases(pages, item["metadata"])}
    except Exception as error:
        return {"report_id": item["metadata"]["report_id"], "error": type(error).__name__}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    archive_path = ROOT / "data/raw/alltxt.zip"
    with zipfile.ZipFile(archive_path) as archive:
        catalog = {}
        identity = []
        for info in archive.infolist():
            metadata = report_metadata(archive_name(info))
            if metadata:
                catalog[metadata["report_id"]] = {"member": info.filename, "metadata": metadata}
                identity.append([info.filename, info.CRC, info.file_size])
    write_json(output / "commitment.json", {
        "archive_identity": fingerprint(identity), "reports": len(catalog), "front_matter_max_page": 20,
        "boundary": "Source-only identity extraction; all report members considered, no question labels.",
    })
    results = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                             initargs=(str(archive_path),)) as pool:
        items = list(catalog.values())
        for start in range(0, len(items), 192):
            for row in pool.map(extract, items[start:start + 192], chunksize=8):
                results.append(row)
            write_jsonl(output / "reports.jsonl", results)
            print(json.dumps({"processed": len(results), "total": len(catalog)}), flush=True)
    write_json(output / "aliases.json", {
        "version": ALIAS_POLICY_VERSION, "archive_identity": fingerprint(identity),
        "reports": {row["report_id"]: row for row in results},
    })
    summary = {"reports": len(results), "errors": sum(bool(row.get("error")) for row in results),
               "reports_with_source_aliases": sum(bool(row.get("aliases")) for row in results),
               "source_alias_references": sum(len(row.get("aliases", [])) for row in results),
               "seconds": time.perf_counter() - started}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
