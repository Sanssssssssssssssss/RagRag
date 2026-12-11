"""Disk-backed inventory of exact cleaned page duplicates; no source deletion."""

import argparse
import hashlib
import json
import sqlite3
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

from ragrag.artifacts import fingerprint, write_json
from ragrag.cleaning import clean_page_rows, report_edge_counts
from ragrag.prepare import archive_name, parse_report, report_metadata
from ragrag.settings import ROOT

_ARCHIVE = None


def initialize(path):
    global _ARCHIVE
    _ARCHIVE = zipfile.ZipFile(path)


def page_identity(page, edges, count):
    kept, _, _ = clean_page_rows(page, {"clean": True, "edge_policy": "facts"}, edges, count)
    # Row type and all delimiters/signs/units remain part of identity.
    payload = [[page["rows"][index]["type"], text] for index, text in kept]
    text = "\n".join(row[1] for row in payload)
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return digest, len(text), text[:300]


def check(item):
    rid = item["metadata"]["report_id"]
    try:
        pages, audit = parse_report(_ARCHIVE.read(item["member"]), item["metadata"])
        if audit["parse_error_lines"]:
            raise ValueError("Malformed source records")
        edges = report_edge_counts(pages)[rid]
        records = []
        for page in pages:
            digest, size, excerpt = page_identity(page, edges, len(pages))
            records.append((page["page_id"], rid, page["stock_code"], str(page["year"]),
                            digest, size, excerpt))
        return {"report_id": rid, "source_sha256": audit["sha256"], "pages": len(pages), "records": records}
    except Exception as error:
        return {"report_id": rid, "error": type(error).__name__, "records": []}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    archive_path = ROOT / "data/raw/alltxt.zip"
    with zipfile.ZipFile(archive_path) as archive:
        # Match ReportArchive's last-member policy.
        catalog, identities = {}, []
        for info in archive.infolist():
            meta = report_metadata(archive_name(info))
            if meta:
                catalog[meta["report_id"]] = {"member": info.filename, "metadata": meta}
                identities.append([info.filename, info.CRC, info.file_size])
    write_json(output / "commitment.json", {
        "archive_identity": fingerprint(identities), "reports": len(catalog), "workers": args.workers,
        "minimum_body_characters": args.minimum_characters,
        "policy": "Exact ordered row type/text after existing facts cleaning; retain signs, empty table "
                  "columns, units, dates and every number. Report metadata prefix is excluded.",
        "boundary": "Inventory only. Equal text in different companies or years does not authorize "
                    "merging provenance or deleting pages. No QA labels or remote model calls.",
    })
    started, totals = time.perf_counter(), {"reports": 0, "errors": 0, "pages": 0}
    database = sqlite3.connect(output / "page-identities.sqlite")
    database.execute("PRAGMA journal_mode=WAL")
    database.execute("CREATE TABLE pages (page_id TEXT PRIMARY KEY, report_id TEXT, stock_code TEXT, "
                     "year TEXT, digest TEXT, characters INTEGER, excerpt TEXT)")
    try:
        with (output / "reports.jsonl").open("w", encoding="utf-8") as stream:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize,
                                     initargs=(str(archive_path),)) as pool:
                items = list(catalog.values())
                # Bound the parent process's completed-task backlog.
                for start in range(0, len(items), 64):
                    for report in pool.map(check, items[start:start + 64], chunksize=2):
                        records = report.pop("records")
                        database.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?, ?)", records)
                        totals["reports"] += 1
                        totals["pages"] += len(records)
                        totals["errors"] += "error" in report
                        stream.write(json.dumps(report, ensure_ascii=False) + "\n")
                    database.commit()
                    stream.flush()
                    write_json(output / "progress.json", {**totals, "seconds": time.perf_counter() - started})
                    print(json.dumps(totals), flush=True)
        database.execute("CREATE INDEX digest_report ON pages (digest, report_id)")
        database.execute(
            "CREATE TABLE duplicate_groups AS SELECT digest, COUNT(*) AS pages, "
            "COUNT(DISTINCT report_id) AS reports, COUNT(DISTINCT stock_code) AS companies, "
            "COUNT(DISTINCT year) AS years, MIN(characters) AS characters "
            "FROM pages WHERE characters >= ? GROUP BY digest HAVING COUNT(*) > 1",
            (args.minimum_characters,))
        database.execute(
            "CREATE TABLE within_report_duplicates AS SELECT digest, report_id, COUNT(*) AS pages "
            "FROM pages WHERE characters >= ? GROUP BY digest, report_id HAVING COUNT(*) > 1",
            (args.minimum_characters,))
        aggregate = database.execute(
            "SELECT COUNT(*), COALESCE(SUM(pages), 0), COALESCE(SUM(pages-1), 0), "
            "COALESCE(SUM(companies>1), 0), COALESCE(SUM(years>1), 0) FROM duplicate_groups").fetchone()
        within = database.execute(
            "SELECT COUNT(*), COUNT(DISTINCT report_id), COALESCE(SUM(pages-1), 0) "
            "FROM within_report_duplicates").fetchone()
        groups = []
        for digest, count, reports, companies, years, size in database.execute(
                "SELECT * FROM duplicate_groups ORDER BY pages DESC, digest LIMIT 100"):
            samples = database.execute(
                "SELECT page_id, excerpt FROM pages WHERE digest=? ORDER BY page_id LIMIT 5", (digest,)).fetchall()
            groups.append({"digest": digest, "pages": count, "reports": reports, "companies": companies,
                           "years": years, "characters": size, "examples": [
                               {"page_id": pid, "excerpt": text} for pid, text in samples]})
        database.commit()
        eligible = database.execute("SELECT COUNT(*) FROM pages WHERE characters >= ?",
                                    (args.minimum_characters,)).fetchone()[0]
        summary = {
            **totals, "eligible_pages": eligible, "exact_duplicate_groups": aggregate[0],
            "pages_in_duplicate_groups": aggregate[1], "excess_duplicate_pages": aggregate[2],
            "cross_company_duplicate_groups": aggregate[3], "cross_year_duplicate_groups": aggregate[4],
            "within_report_duplicate_groups": within[0], "reports_with_internal_duplicates": within[1],
            "within_report_excess_pages": within[2], "seconds": time.perf_counter() - started,
        }
        write_json(output / "summary.json", summary)
        write_json(output / "largest-groups.json", groups)
        print(json.dumps(summary), flush=True)
    finally:
        database.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--minimum-characters", type=int, default=200)
    run(parser.parse_args())
