"""Compare source-only text availability against independently downloaded PDF text layers."""

import argparse
import hashlib
import json
import re
from collections import Counter

from ragrag.archive import ReportArchive
from ragrag.artifacts import read_jsonl, write_json, write_jsonl
from ragrag.prepare import parse_report
from ragrag.settings import ROOT


def compact(text):
    return re.sub(r"\s+|[|]", "", text)


def amounts(text):
    return {value.replace(",", "") for value in
            re.findall(r"(?<![\d.])[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d{5,})(?:\.\d+)?(?![\d.])", text)}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    sources = {}
    for directory in args.sources:
        for path in (ROOT / directory).glob("*/receipt.json"):
            receipt = json.loads(path.read_text(encoding="utf-8"))
            rid = receipt["report_id"]
            if rid in sources:
                raise ValueError("Duplicate PDF source for one report")
            if hashlib.sha256(path.with_name("original.pdf").read_bytes()).hexdigest() != receipt["sha256"]:
                raise ValueError("Downloaded PDF changed")
            sources[rid] = (path, receipt)
    selection = json.loads((ROOT / args.selection).read_text(encoding="utf-8"))
    expected = {row["report_id"] for row in selection["reports"]}
    if set(sources) - expected:
        raise ValueError("PDF source falls outside the declared source-only training selection")
    write_json(output / "commitment.json", {
        "selection": selection, "available_reports": sorted(sources), "missing_reports": sorted(expected - sources.keys()),
        "boundary": "Source-only availability diagnostics. Exact prose anchors can fail due to layout/encoding; "
        "number-set differences do not establish correctness. No answer labels or queries are used, and "
        "unseen-company test documents are excluded. Missing native text may be an intentional image.",
    })
    archive, reports, details = ReportArchive(), [], []
    try:
        for rid, (path, receipt) in sorted(sources.items()):
            pages, original = parse_report(archive.archive.read(archive.members[rid]), archive.reports[rid])
            native = {row["page"]: row for row in read_jsonl(path.with_name("native-text.jsonl"))}
            normalized = {number: compact(row["text"]) for number, row in native.items()}
            alignment = Counter()
            report_details = []
            for page in pages:
                number = page["page"]
                body = [row for row in page["rows"] if row["type"] not in {"页眉", "页脚"}]
                text = "\n".join(row["text"] for row in body)
                local = normalized.get(number, "")
                anchors = []
                for row in body:
                    value = compact(row["text"])
                    if row["type"] != "excel" and len(value) >= 80 and len(re.findall(r"[\u4e00-\u9fff]", value)) >= 25:
                        for offset in sorted({0, max(0, len(value) // 2 - 20), len(value) - 40}):
                            anchors.append(value[offset:offset + 40])
                for anchor in list(dict.fromkeys(anchors))[:12]:
                    if anchor in local:
                        alignment["same_page"] += 1
                    else:
                        matched = [p for p, value in normalized.items() if anchor in value]
                        if len(matched) == 1:
                            alignment[f"offset_{matched[0] - number}"] += 1
                        elif matched:
                            alignment["ambiguous_other_page"] += 1
                        else:
                            alignment["unmatched"] += 1
                native_text = native.get(number, {}).get("text", "")
                original_amounts, native_amounts = amounts(text), amounts(native_text)
                original_chars, native_chars = len(compact(text)), len(compact(native_text))
                row = {
                    "report_id": rid, "page": number, "archive_body_characters": original_chars,
                    "native_characters": native_chars,
                    "low_archive_ratio": native_chars >= 500 and original_chars < native_chars * .4,
                    "archive_amounts": len(original_amounts), "native_amounts": len(native_amounts),
                    "native_amounts_absent_from_archive": sorted(native_amounts - original_amounts),
                    "archive_amounts_absent_from_native": sorted(original_amounts - native_amounts),
                }
                report_details.append(row)
            details.extend(report_details)
            result = {
                "report_id": rid, "pdf_sha256": receipt["sha256"], "archive_sha256": original["sha256"],
                "archive_recorded_pages": len(pages), "pdf_pages": receipt["pages"],
                "prose_anchor_alignment": dict(alignment),
                "low_archive_ratio_pages": [row["page"] for row in report_details if row["low_archive_ratio"]],
                "archive_characters": sum(row["archive_body_characters"] for row in report_details),
                "native_characters_on_archive_pages": sum(row["native_characters"] for row in report_details),
                "native_pages_without_text": receipt["pages_without_text"],
                "number_set_difference_boundary": "Page-level diagnostic only; duplicated disclosures, font "
                "extraction, units and column identity still require source review.",
            }
            reports.append(result)
            print(json.dumps({"report": rid, "low_archive_ratio_pages": len(result["low_archive_ratio_pages"]),
                              "anchors": dict(alignment)}), flush=True)
    finally:
        archive.close()
    write_jsonl(output / "pages.jsonl", details)
    write_json(output / "summary.json", {
        "reports": reports, "reports_available": len(sources), "reports_expected": len(expected),
        "pages_compared": len(details), "low_archive_ratio_pages": sum(row["low_archive_ratio"] for row in details),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
