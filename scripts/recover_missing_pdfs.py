"""Find original filings for source reports whose archive body is entirely missing."""

import argparse
import contextlib
import io
import json
import re
from datetime import date, timedelta
from types import SimpleNamespace

import httpx
from probe_pdf_recovery import run as probe_pdf

from ragrag.archive import ReportArchive
from ragrag.artifacts import write_json
from ragrag.settings import ROOT

MISSING_REPORTS = (
    "300966-2021", "300809-2021", "002941-2021", "002961-2019",
    "002890-2020", "002953-2021", "300540-2021",
)


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    catalog = ReportArchive()
    results = []
    try:
        with httpx.Client(timeout=45, follow_redirects=True, headers={
            "User-Agent": "Mozilla/5.0", "Referer": "https://www.cninfo.com.cn/",
        }) as client:
            for report_id in args.reports:
                metadata = catalog.reports[report_id]
                published = date.fromisoformat(metadata["filename"].split("/")[-1][:10])
                query = {
                    "pageNum": "1", "pageSize": "30", "tabName": "fulltext", "column": "szse",
                    "searchkey": metadata["company"], "category": "category_ndbg_szsh", "isHLtitle": "false",
                    "seDate": f"{published - timedelta(days=2)}~{published + timedelta(days=2)}",
                }
                result = {"report_id": report_id, "query": query}
                try:
                    prefixes = {"", metadata["company"], metadata["company_full"],
                                metadata["company"] + "：", metadata["company"] + ":",
                                metadata["company_full"] + "：", metadata["company_full"] + ":"}
                    titles = {prefix + suffix + revision
                              for prefix in prefixes
                              for suffix in (f"{metadata['year']}年年度报告", f"{metadata['year']}年年度报告全文",
                                             f"{metadata['year']}年年度报告_全文",
                                             f"{metadata['year']}年年度报告（全文）",
                                             f"{metadata['year']}年年度报告(全文)",
                                             f"{metadata['year']}年度报告")
                              for revision in ("", "(更正后)", "（更正后）", "(修订版)", "（修订版）",
                                               "(更新前)", "（更新前）", "修订稿", "(修订稿)", "（修订稿）")}
                    result["query_attempts"] = []
                    selected = []
                    for category in ("category_ndbg_szsh", ""):
                        attempt = {**query, "category": category}
                        response = client.post("https://www.cninfo.com.cn/new/hisAnnouncement/query", data=attempt)
                        response.raise_for_status()
                        announcements = response.json().get("announcements") or []
                        candidates = [
                            {key: item.get(key) for key in ("secCode", "announcementTitle", "adjunctUrl")}
                            for item in announcements
                        ]
                        result["query_attempts"].append({"query": attempt, "announcement_candidates": candidates})
                        result["announcement_candidates"] = candidates
                        selected = [
                            item for item in announcements
                            if item["secCode"] == metadata["stock_code"]
                            and re.sub(r"\s+|<[^>]+>", "", item["announcementTitle"]) in titles
                        ]
                        if selected:
                            break
                    if len(selected) != 1:
                        raise ValueError(f"Expected one exact issuer/year/full-report match, got {len(selected)}")
                    item = selected[0]
                    relative = item["adjunctUrl"]
                    if not re.fullmatch(r"finalpage/\d{4}-\d{2}-\d{2}/\d+\.PDF", relative, re.I):
                        raise ValueError("Unexpected official PDF path")
                    result["announcement"] = item
                    destination = output / report_id
                    with contextlib.redirect_stdout(io.StringIO()):
                        probe_pdf(SimpleNamespace(
                            url=f"https://static.cninfo.com.cn/{relative}",
                            report_id=report_id, output=str(destination.relative_to(ROOT))))
                    receipt = json.loads((destination / "receipt.json").read_text(encoding="utf-8"))
                    result.update({key: receipt[key] for key in
                                   ("sha256", "bytes", "pages", "pages_with_text", "total_characters", "resolved_url")})
                except Exception as error:
                    result.update(error=type(error).__name__, message=str(error)[:300])
                results.append(result)
                write_json(output / "progress.json", results)
                print(json.dumps({key: result[key] for key in
                                  ("report_id", "pages", "pages_with_text", "error", "message") if key in result}),
                      flush=True)
    finally:
        catalog.close()
    write_json(output / "summary.json", {
        "reports": results, "errors": sum("error" in row for row in results),
        "boundary": "Official announcement issuer, year, full-report title and publication date matched. "
                    "PDF hashes and native text-layer diagnostics retained. Content/OCR accuracy is separate. "
                    "Report selection is supplied explicitly; missing matches remain failures.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--reports", nargs="+", default=list(MISSING_REPORTS))
    run(parser.parse_args())
