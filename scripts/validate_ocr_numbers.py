"""Recheck selected OCR numbers with token boundaries, signs and repeated counts."""

import argparse
import json
import re
from collections import Counter

from ragrag.artifacts import write_json
from ragrag.settings import ROOT


def occurrences(value, text):
    return len(re.findall(r"(?<![\d,.\-−])" + re.escape(value) + r"(?![\d,.])", text))


def check(data, reference):
    text = "\n".join(line["text"] for line in data["lines"])
    expected = Counter(reference.get("single_values", []))
    for row in reference["rows"]:
        expected.update(row["values"])
    matched = {value: min(count, occurrences(value, text)) for value, count in expected.items()}
    ordered = 0
    for row in reference["rows"]:
        pattern = r"(?<![\d,.\-−])" + r"\s+".join(map(re.escape, row["values"])) + r"(?![\d,.])"
        ordered += any(re.search(pattern, line["text"]) is not None for line in data["lines"])
    return {
        "selected_occurrences": sum(expected.values()), "exact_occurrences": sum(matched.values()),
        "missing": {value: count - matched[value] for value, count in expected.items() if count > matched[value]},
        "rows_with_ordered_values": ordered, "selected_rows": len(reference["rows"]),
        "signed_checks": {value: occurrences(value, text) > 0 for value in reference.get("signed_amount_checks", [])},
        "unit_present": reference["unit"] in text,
    }


def run(args):
    base = ROOT / "runs/longrun-20261021"
    references = {10: json.loads((base / "ocr-reference-v1.json").read_text(encoding="utf-8")),
                  180: json.loads((base / "ocr-reference-page180.json").read_text(encoding="utf-8"))}
    results = []
    for name in args.runs.split(","):
        for page, reference in references.items():
            for path in (base / name).glob(f"*/page-{page}.json"):
                data = json.loads(path.read_text(encoding="utf-8"))
                if "lines" in data:
                    results.append({"run": name, "variant": path.parent.name, "page": page,
                                    **check(data, reference)})
    write_json(ROOT / args.output, {
        "results": results,
        "boundary": "Supersedes substring-only numeric checks. Selected agent-transcribed cells only, "
                    "not full-page OCR accuracy, human validation, or verified column alignment.",
    })
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="rapidocr-pilot-v1,rapidocr-pilot-v2,rapidocr-tcl-full-v1")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
