"""Measure source rows restored by conservative page-edge cleaning."""

import argparse
import json
import time
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from ragrag.artifacts import fingerprint, write_json
from ragrag.cleaning import clean_page_rows, report_edge_counts
from ragrag.prepare import archive_name, parse_report, report_metadata
from ragrag.settings import ROOT

_ARCHIVE = None
_POLICY = None


def initialize(path, policy):
    global _ARCHIVE, _POLICY
    _ARCHIVE = zipfile.ZipFile(path)
    _POLICY = policy


def compare(item):
    pages, audit = parse_report(_ARCHIVE.read(item["member"]), item["metadata"])
    edges = report_edge_counts(pages)
    changes, counts = [], Counter()
    for page in pages:
        before, _, _ = clean_page_rows(page, {"clean": True}, edges[page["report_id"]], len(pages))
        after, _, retained = clean_page_rows(
            page, {"clean": True, "edge_policy": _POLICY}, edges[page["report_id"]], len(pages))
        if before == after:
            continue
        before_map, after_map = dict(before), dict(after)
        added = [{"row": index, "type": page["rows"][index]["type"], "text": text}
                 for index, text in after if index not in before_map]
        removed = [{"row": index, "text": text} for index, text in before if index not in after_map]
        changes.append({"page_id": page["page_id"], "added": added, "removed": removed})
        counts.update(retained)
        counts["changed_pages"] += 1
        counts["restored_empty_pages"] += int(not before and bool(after))
        counts["added_rows"] += len(added)
        counts["removed_rows"] += len(removed)
    return {"report_id": item["metadata"]["report_id"], "source_sha256": audit["sha256"],
            "parse_errors": len(audit["parse_error_lines"]), "counts": dict(counts), "changes": changes}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    path = ROOT / "data/raw/alltxt.zip"
    with zipfile.ZipFile(path) as archive:
        catalog = {}
        identity = []
        for info in archive.infolist():
            if meta := report_metadata(archive_name(info)):
                catalog[meta["report_id"]] = {"member": info.filename, "metadata": meta}
                identity.append([info.filename, info.CRC, info.file_size])
    write_json(output / "commitment.json", {
        "archive_identity": fingerprint(identity), "reports": len(catalog),
        "baseline": "legacy edge cleaning", "candidate": args.policy,
        "boundary": "All source reports, no QA labels; added text is not automatically correct or relevant.",
    })
    totals, changed_reports, started = Counter(), 0, time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(str(path), args.policy)) as pool:
        with (output / "reports.jsonl").open("w", encoding="utf-8") as stream:
            for number, result in enumerate(pool.map(compare, catalog.values(), chunksize=8), 1):
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                totals.update(result["counts"])
                changed_reports += bool(result["changes"])
                if number % 200 == 0:
                    stream.flush()
                    print(json.dumps({"processed": number, "total": len(catalog)}), flush=True)
    summary = {"reports": len(catalog), "changed_reports": changed_reports,
               **totals, "seconds": time.perf_counter() - started}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--policy", choices=["facts", "conservative"], default="conservative")
    run(parser.parse_args())
