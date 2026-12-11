"""Verify word conservation and unchanged horizontal pages across PDF layout versions."""

import argparse
import hashlib
import json
from collections import Counter

from ragrag.artifacts import read_jsonl, write_json
from ragrag.settings import ROOT


def load(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = (directory / manifest["pages_file"]).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("Pages escaped their source directory")
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["pages_sha256"]:
        raise ValueError("Prepared source pages changed")
    return manifest, read_jsonl(path)


def run(args):
    before, after = ROOT / args.before, ROOT / args.after
    old_ids = {path.parent.name for path in before.glob("*/manifest.json")}
    new_ids = {path.parent.name for path in after.glob("*/manifest.json")}
    if old_ids != new_ids:
        raise ValueError("Compared report inventories differ")
    results = []
    for rid in sorted(old_ids):
        old_manifest, old_pages = load(before / rid)
        new_manifest, new_pages = load(after / rid)
        if any(old_manifest[key] != new_manifest[key] for key in ("report_id", "source_pdf", "original_text_sha256")):
            raise ValueError("Compared layouts use different source files")
        if [page["page_id"] for page in old_pages] != [page["page_id"] for page in new_pages]:
            raise ValueError("Compared physical page inventories differ")
        changed, rotated, oblique, failures = [], [], [], []
        for old, new in zip(old_pages, new_pages, strict=True):
            old_words = Counter(word["text"] for row in old["rows"] for word in row.get("ocr_segments", []))
            new_words = Counter(word["text"] for row in new["rows"] for word in row.get("ocr_segments", []))
            orientation = new["extraction"].get("orientation", {})
            if old_words != new_words:
                failures.append({"page": new["page"], "reason": "native_word_inventory_changed"})
            if orientation.get("rotated_characters"):
                rotated.append(new["page"])
            if orientation.get("oblique_characters"):
                oblique.append(new["page"])
            if old["rows"] != new["rows"]:
                changed.append(new["page"])
                if not orientation.get("frames"):
                    failures.append({"page": new["page"], "reason": "ordinary_horizontal_rows_changed"})
        results.append({"report_id": rid, "pages": len(new_pages), "changed_layout_pages": changed,
                        "rotated_pages": rotated, "oblique_pages": oblique, "failures": failures,
                        "before_pages_sha256": old_manifest["pages_sha256"],
                        "after_pages_sha256": new_manifest["pages_sha256"]})
    result = {"reports": results, "total_pages": sum(row["pages"] for row in results),
              "failures": sum(len(row["failures"]) for row in results),
              "boundary": "Native word inventory and unaffected-page equality, not table-cell accuracy."}
    write_json(ROOT / args.output, result)
    print(json.dumps({**result, "reports": [
        {key: value for key, value in row.items() if not key.endswith("sha256")} for row in results]}), flush=True)
    if result["failures"]:
        raise ValueError("Native word conservation or unchanged-page verification failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
