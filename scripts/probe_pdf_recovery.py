"""Download one verified public annual report and measure its native text layer."""

import argparse
import hashlib
import json
from datetime import datetime, timezone

import httpx
import pymupdf

from ragrag.artifacts import write_json, write_jsonl
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    response = httpx.get(args.url, timeout=90, follow_redirects=True)
    response.raise_for_status()
    if not response.content.startswith(b"%PDF"):
        raise ValueError("The public URL did not return a PDF")
    path = output / "original.pdf"
    path.write_bytes(response.content)
    receipt = {
        "requested_url": args.url, "resolved_url": str(response.url), "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "bytes": len(response.content), "sha256": hashlib.sha256(response.content).hexdigest(),
        "report_id": args.report_id, "pymupdf_version": pymupdf.VersionBind,
    }
    with pymupdf.open(path) as document:
        rows = []
        for number, page in enumerate(document, 1):
            text = page.get_text("text", sort=True)
            rows.append({"page": number, "text": text, "characters": len(text.strip()),
                         "images": len(page.get_images())})
        write_jsonl(output / "native-text.jsonl", rows)
        receipt.update(pages=len(document), pages_with_text=sum(row["characters"] > 0 for row in rows),
                       total_characters=sum(row["characters"] for row in rows),
                       pages_without_text=[row["page"] for row in rows if not row["characters"]])
        for number in [1, 4, 8, 10, 100]:
            if number <= len(document):
                document[number - 1].get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25)).save(output / f"page-{number}.png")
    write_json(output / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--report-id", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
