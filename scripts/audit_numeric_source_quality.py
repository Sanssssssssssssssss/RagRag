"""Inventory malformed numeric runs in all archived reports without repairing digits."""

import argparse
import json
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

from ragrag.artifacts import fingerprint, write_json
from ragrag.prepare import archive_name, parse_report, report_metadata
from ragrag.settings import ROOT
from ragrag.source_repair import NUMBER, NUMERIC_RUN

_ARCHIVE = None


def initialize(path):
    global _ARCHIVE
    _ARCHIVE = zipfile.ZipFile(path)


def check(item):
    rid = item["metadata"]["report_id"]
    try:
        pages, audit = parse_report(_ARCHIVE.read(item["member"]), item["metadata"])
        suspects, token_count, row_count, long_integers = [], 0, 0, 0
        for page in pages:
            count, examples = 0, []
            for index, row in enumerate(page["rows"]):
                if row["type"] in {"页眉", "页脚"}:
                    continue
                row_count += 1
                for match in NUMERIC_RUN.finditer(row["text"]):
                    value = match.group()
                    token_count += 1
                    if re.fullmatch(r"\d{16,}", value):
                        long_integers += 1
                    malformed = (len(value) >= 8 and not NUMBER.fullmatch(value)
                                 and ("," in value or (value.count(".") > 1 and
                                                      len(re.sub(r"\D", "", value)) >= 10)))
                    if malformed:
                        count += 1
                        if len(examples) < 5:
                            examples.append({"row": index, "token": value[:160],
                                             "token_truncated": len(value) > 160,
                                             "row_excerpt": row["text"][:240]})
            if count:
                suspects.append({"page_id": page["page_id"], "page": page["page"],
                                 "malformed_numeric_runs": count, "examples": examples})
        return {
            "report_id": rid, "source_sha256": audit["sha256"], "parse_error_lines": audit["parse_error_lines"],
            "pages": len(pages), "body_rows": row_count, "numeric_runs": token_count,
            "malformed_numeric_runs": sum(page["malformed_numeric_runs"] for page in suspects),
            "flagged_pages": len(suspects), "long_integer_runs_diagnostic_only": long_integers,
            "page_details": suspects,
        }
    except Exception as error:
        return {"report_id": rid, "error": type(error).__name__}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    path = ROOT / "data/raw/alltxt.zip"
    with zipfile.ZipFile(path) as archive:
        catalog = [{"member": info.filename, "metadata": metadata}
                   for info in archive.infolist() if (metadata := report_metadata(archive_name(info)))]
        identity = fingerprint([[info.filename, info.CRC, info.file_size] for info in archive.infolist()
                                if report_metadata(archive_name(info))])
    write_json(output / "commitment.json", {
        "archive_identity": identity, "reports": len(catalog), "workers": args.workers,
        "selection": "All report source records, no QA labels, answers or model calls.",
        "policy": "Invalid comma grouping or multiple decimal points in long contiguous numeric runs. "
                  "Long well-formed integers are counted separately and never assumed corrupt.",
        "boundary": "Diagnostic repair queue, not an error-rate estimate. Serial identifiers, version strings "
                    "and source typography can also trigger flags. No digits or source rows are modified. "
                    "Any future repair requires independently matched PDF evidence.",
    })
    started, reports = time.perf_counter(), []
    with (output / "reports.jsonl").open("w", encoding="utf-8") as report_stream:
        with (output / "pages.jsonl").open("w", encoding="utf-8") as page_stream:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize, initargs=(str(path),)) as pool:
                for number, result in enumerate(pool.map(check, catalog, chunksize=4), 1):
                    pages = result.pop("page_details", [])
                    for page in pages:
                        page_stream.write(json.dumps({"report_id": result["report_id"],
                                                      "source_sha256": result["source_sha256"], **page},
                                                     ensure_ascii=False) + "\n")
                    reports.append(result)
                    report_stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                    if number % 100 == 0 or number == len(catalog):
                        report_stream.flush()
                        page_stream.flush()
                        print(json.dumps({"processed": number, "total": len(catalog)}), flush=True)
    successful = [row for row in reports if "error" not in row]
    queue = sorted((row for row in successful if row["flagged_pages"]),
                   key=lambda row: (-row["malformed_numeric_runs"], row["report_id"]))
    summary = {
        "reports": len(reports), "errors": len(reports) - len(successful),
        "reports_with_flags": len(queue),
        **{key: sum(row[key] for row in successful)
           for key in ("pages", "body_rows", "numeric_runs", "malformed_numeric_runs", "flagged_pages",
                       "long_integer_runs_diagnostic_only")},
        "seconds": time.perf_counter() - started,
        "boundary": "Flag counts describe source syntax anomalies requiring PDF review, not confirmed bad values.",
    }
    write_json(output / "summary.json", summary)
    write_json(output / "repair-queue.json", queue)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args())
