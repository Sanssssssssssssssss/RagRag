"""Flag sparse extracted reports for source review, without changing the corpus."""

import argparse
import json

from ragrag.artifacts import write_json
from ragrag.settings import ROOT


def review(name, threshold):
    target = ROOT / "runs" / name
    reports = json.loads((target / "reports.json").read_text(encoding="utf-8"))
    flagged = []
    for report in reports:
        if report.get("error"):
            flagged.append({"report_id": report["report_id"], "reason": "parse_error"})
        elif report["empty_pages_after_processing"] / report["pages"] > threshold:
            flagged.append({
                "report_id": report["report_id"], "reason": "many_pages_without_indexable_text",
                "pages": report["pages"], "empty_pages": report["empty_pages_after_processing"],
                "empty_fraction": report["empty_pages_after_processing"] / report["pages"],
                "action": "Inspect the original PDF and text extraction/OCR; do not infer completeness.",
            })
    result = {
        "reports": len(reports), "threshold_empty_fraction": threshold,
        "scope": "Declared heuristic for source review, not a semantic completeness or OCR accuracy score.",
        "flagged": flagged,
    }
    write_json(target / "quality-review.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--empty-fraction", type=float, default=0.25)
    args = parser.parse_args()
    if not 0 <= args.empty_fraction <= 1:
        parser.error("--empty-fraction must be between zero and one")
    review(args.name, args.empty_fraction)
