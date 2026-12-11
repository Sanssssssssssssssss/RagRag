"""Scan every original report for unresolved PDF character-ID placeholders."""

import argparse
import hashlib
import json
import re

from ragrag.archive import ReportArchive
from ragrag.artifacts import write_json
from ragrag.prepare import parse_report
from ragrag.settings import ROOT

CID = re.compile(r"\(cid:\d+\)")


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    archive, matches = ReportArchive(), []
    try:
        with (output / "reports.jsonl").open("w", encoding="utf-8") as stream:
            for number, (rid, member) in enumerate(archive.members.items(), 1):
                data = archive.archive.read(member)
                if b"(cid:" not in data:
                    continue
                pages, audit = parse_report(data, archive.reports[rid])
                affected = []
                for page in pages:
                    text = "\n".join(row["text"] for row in page["rows"]
                                     if row["type"] not in {"页眉", "页脚"})
                    count = len(CID.findall(text))
                    if not count:
                        continue
                    remainder = CID.sub("", text)
                    affected.append({
                        "page_id": page["page_id"], "cid_tokens": count,
                        "remaining_han_characters": len(re.findall(r"[\u4e00-\u9fff]", remainder)),
                        "remaining_nonspace_characters": len(re.sub(r"\s", "", remainder)),
                    })
                row = {
                    "report_id": rid, "source_sha256": hashlib.sha256(data).hexdigest(),
                    "pages": len(pages), "affected_pages": affected,
                    "cid_tokens": sum(page["cid_tokens"] for page in affected),
                    "parse_errors": len(audit["parse_error_lines"]),
                }
                matches.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                print(json.dumps({"scanned": number, "report_id": rid,
                                  "affected_pages": len(affected), "cid_tokens": row["cid_tokens"]}), flush=True)
        write_json(output / "summary.json", {
            "archive_identity": archive.catalog_identity, "scanned_reports": len(archive.members),
            "affected_reports": len(matches), "affected_pages": sum(len(row["affected_pages"]) for row in matches),
            "cid_tokens": sum(row["cid_tokens"] for row in matches),
            "parse_errors_in_flagged_reports": sum(row["parse_errors"] for row in matches),
            "boundary": "CID placeholders show unresolved font mapping in extracted text; counts are not OCR "
                        "error rates. Original bytes are preserved. Recovery requires the original PDF.",
        })
    finally:
        archive.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
