"""Explicit PDF extraction overlays bound to the original archived report."""

import hashlib
import json
from pathlib import Path


def load_recovery_catalog(path):
    """Resolve a user-selected manifest list while detecting source-version drift."""
    path = Path(path).resolve()
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog.get("format") != "ragrag-recovery-catalog-v1" or not isinstance(catalog.get("sources"), list):
        raise ValueError("Unsupported recovery catalog")
    manifests, seen = [], set()
    for source in catalog["sources"]:
        manifest_path = (path.parent / source["manifest"]).resolve()
        blob = manifest_path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != source["manifest_sha256"]:
            raise ValueError("Recovery catalog manifest changed")
        manifest = json.loads(blob)
        if manifest["report_id"] != source["report_id"] or source["report_id"] in seen:
            raise ValueError("Recovery catalog report identity is mismatched or duplicated")
        seen.add(source["report_id"])
        manifests.append(manifest_path)
    return manifests


class RecoveredSources:
    def __init__(self, manifests=()):
        self.reports = {}
        for path in manifests:
            path = Path(path).resolve()
            manifest = json.loads(path.read_text(encoding="utf-8"))
            rid = manifest["report_id"]
            if rid in self.reports:
                raise ValueError("Multiple recovered versions were supplied for one report")
            pages_path = (path.parent / manifest["pages_file"]).resolve()
            if not pages_path.is_relative_to(path.parent):
                raise ValueError("Recovered pages must be inside their manifest directory")
            self.reports[rid] = (manifest, pages_path)

    def read(self, report_id, source_sha256, metadata, *, original_pages=None):
        manifest, path = self.reports[report_id]
        if manifest["original_text_sha256"] != source_sha256:
            raise ValueError("Recovered text refers to another original source version")
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != manifest["pages_sha256"]:
            raise ValueError("Recovered pages changed after validation")
        pages = [json.loads(line) for line in blob.decode("utf-8").splitlines()]
        if len(pages) != manifest["source_pdf"]["physical_pages"]:
            raise ValueError("Recovered PDF page inventory is incomplete")
        originals = {page["page_id"]: page for page in (original_pages or [])}
        for number, page in enumerate(pages, 1):
            if page["page"] != number or page["page_id"] != f"{report_id}:{number}":
                raise ValueError("Recovered physical page identity is inconsistent")
            if any(page[key] != metadata[key] for key in
                   ("report_id", "stock_code", "year", "company", "company_full")):
                raise ValueError("Recovered report company or year differs from the source catalog")
            extraction = page.get("extraction", {})
            if (extraction.get("method") not in {"ocr", "pdf_native", "archive_text"}
                    or extraction.get("pdf_sha256") != manifest["source_pdf"]["sha256"]):
                raise ValueError("Recovered pages lack extraction and PDF provenance")
            if extraction.get("method") == "archive_text":
                original = originals.get(page["page_id"])
                if (original is None or page["rows"] != original["rows"]
                        or extraction.get("original_text_sha256") != source_sha256
                        or extraction.get("layout") != "plain"):
                    raise ValueError("Retained archive rows differ from their original source")
            if not isinstance(page.get("rows"), list) or any(
                not isinstance(row.get("text"), str) or row.get("type") not in {"text", "excel", "页眉", "页脚"}
                for row in page["rows"]
            ):
                raise ValueError("Invalid recovered source rows")
        return pages, manifest
