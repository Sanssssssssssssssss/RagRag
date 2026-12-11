"""Package explicitly selected source manifests without moving or rewriting them."""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from ragrag.artifacts import write_json
from ragrag.recovered_sources import load_recovery_catalog
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve existing source catalogs")
    sources, seen = [], set()
    for relative in args.manifests:
        path = (ROOT / relative).resolve()
        blob = path.read_bytes()
        manifest = json.loads(blob)
        rid = manifest["report_id"]
        if rid in seen:
            raise ValueError("Choose one explicit source version per report")
        seen.add(rid)
        sources.append({
            "report_id": rid, "manifest": Path(os.path.relpath(path, output.parent)).as_posix(),
            "manifest_sha256": hashlib.sha256(blob).hexdigest(),
            "original_text_sha256": manifest["original_text_sha256"],
            "pdf_sha256": manifest["source_pdf"]["sha256"],
            "physical_pages": manifest["source_pdf"]["physical_pages"],
        })
    write_json(output, {
        "format": "ragrag-recovery-catalog-v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "sources": sorted(sources, key=lambda row: row["report_id"]),
        "boundary": "Explicit source selection, not an accuracy certificate or automatic default promotion. "
                    "Manifest, page, original-text and report-identity checks still apply when loaded. "
                    "Unverified OCR values remain excluded from exact source-cell calculations.",
    })
    assert len(load_recovery_catalog(output)) == len(sources)
    print(json.dumps({"sources": len(sources), "physical_pages": sum(row["physical_pages"] for row in sources),
                      "output": str(output)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
