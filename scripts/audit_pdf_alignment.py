"""Check page numbering using original archive prose anchors in a downloaded PDF."""

import argparse
import json
import re
import unicodedata

from ragrag.archive import ReportArchive
from ragrag.artifacts import read_jsonl, write_json
from ragrag.prepare import parse_report
from ragrag.settings import ROOT


def compact(text):
    return re.sub(r"[^A-Za-z0-9\u4e00-\u9fff]", "", unicodedata.normalize("NFKC", text))


def run(args):
    source = ROOT / args.source
    receipt = json.loads((source / "receipt.json").read_text(encoding="utf-8"))
    pdf_pages = {row["page"]: compact(row["text"]) for row in read_jsonl(source / "native-text.jsonl")}
    archive = ReportArchive()
    try:
        report_id = receipt["report_id"]
        pages, original = parse_report(archive.archive.read(archive.members[report_id]), archive.reports[report_id])
    finally:
        archive.close()
    results = []
    for page in pages:
        choices = []
        for index, row in enumerate(page["rows"]):
            if row["type"] in {"页眉", "页脚", "excel"}:
                continue
            text = compact(row["text"])
            if len(re.findall(r"[\u4e00-\u9fff]", text)) < 30:
                continue
            anchor = text[:80]
            if anchor not in {value[1] for value in choices}:
                choices.append((index, anchor))
        choices = sorted(choices, key=lambda item: (-len(item[1]), item[0]))[:3]
        for index, anchor in choices:
            number = page["page"]
            matching = [candidate for candidate in range(max(1, number - 2), number + 3)
                        if anchor in pdf_pages.get(candidate, "")]
            results.append({
                "page": number, "source_row": index, "anchor": anchor,
                "same_physical_page": number in matching,
                "nearby_matching_pages": matching,
            })
    report = {
        "report_id": receipt["report_id"], "original_text_sha256": original["sha256"],
        "pdf_sha256": receipt["sha256"], "pdf_url": receipt["resolved_url"],
        "pdf_pages": receipt["pages"], "archive_last_page": max(page["page"] for page in pages),
        "anchors": len(results), "same_page_anchors": sum(row["same_physical_page"] for row in results),
        "only_nearby_page_anchors": sum(bool(row["nearby_matching_pages"]) and not row["same_physical_page"]
                                      for row in results),
        "unmatched_anchors": sum(not row["nearby_matching_pages"] for row in results), "results": results,
        "boundary": "Prose-anchor and physical-page consistency only. Does not validate numeric cells, images, "
                    "unmatched pages or exact equivalence of every filing byte.",
    }
    write_json(ROOT / args.output, report)
    print(json.dumps({key: value for key, value in report.items() if key != "results"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
