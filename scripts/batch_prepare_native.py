"""Create native PDF overlays for a frozen source-only selection."""

import argparse
import contextlib
import io
import json
from types import SimpleNamespace

from prepare_native_pdf import run as prepare_native

from ragrag.artifacts import write_json
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    selected = json.loads((ROOT / args.selection).read_text(encoding="utf-8"))["reports"]
    sources = {}
    for directory in args.sources:
        for path in (ROOT / directory).glob("*/receipt.json"):
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if receipt["report_id"] in sources:
                raise ValueError("Duplicate report source")
            sources[receipt["report_id"]] = path.parent
    if set(sources) != {report["report_id"] for report in selected}:
        raise ValueError("Source inventory differs from the frozen selection")
    write_json(output / "commitment.json", {"selection": args.selection, "sources": args.sources,
                                           "layout": args.layout, "reports": [row["report_id"] for row in selected]})
    results = []
    for metadata in selected:
        rid = metadata["report_id"]
        receipt = {"report_id": rid}
        try:
            destination = output / rid
            with contextlib.redirect_stdout(io.StringIO()):
                prepare_native(SimpleNamespace(
                    source=str(sources[rid].relative_to(ROOT)), output=str(destination.relative_to(ROOT)),
                    layout=args.layout, ocr_below_characters=150))
            manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
            receipt.update(manifest=str((destination / "manifest.json").relative_to(ROOT)),
                           pages=manifest["source_pdf"]["physical_pages"],
                           low_text_pages=len(manifest["pages_requiring_ocr"]))
        except Exception as error:
            receipt["error"] = type(error).__name__
        results.append(receipt)
        write_json(output / "progress.json", results)
        print(json.dumps(receipt), flush=True)
    write_json(output / "summary.json", {"reports": results, "errors": sum("error" in row for row in results)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--layout", choices=["plain", "coordinates"], default="coordinates")
    run(parser.parse_args())
