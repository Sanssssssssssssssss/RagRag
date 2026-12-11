import hashlib
import json

import pytest

from ragrag.artifacts import write_json, write_jsonl
from ragrag.recovered_sources import RecoveredSources, load_recovery_catalog


def bundle(tmp_path):
    meta = {"report_id": "000100-2021", "stock_code": "000100", "year": "2021",
            "company": "TCL科技", "company_full": "TCL科技集团股份有限公司"}
    page = {**meta, "page": 1, "page_id": "000100-2021:1",
            "extraction": {"method": "ocr", "pdf_sha256": "a" * 64},
            "rows": [{"type": "text", "text": "扫描年报原文"}]}
    write_jsonl(tmp_path / "pages.jsonl", [page])
    manifest = {"report_id": meta["report_id"], "pages_file": "pages.jsonl",
                "pages_sha256": hashlib.sha256((tmp_path / "pages.jsonl").read_bytes()).hexdigest(),
                "original_text_sha256": "b" * 64,
                "source_pdf": {"physical_pages": 1, "sha256": "a" * 64}}
    write_json(tmp_path / "manifest.json", manifest)
    return meta, manifest


def test_recovered_pages_remain_bound_to_original_source_and_identity(tmp_path):
    meta, manifest = bundle(tmp_path)
    store = RecoveredSources([tmp_path / "manifest.json"])
    assert store.read(meta["report_id"], "b" * 64, meta)[0][0]["extraction"]["method"] == "ocr"
    with pytest.raises(ValueError, match="original source"):
        store.read(meta["report_id"], "c" * 64, meta)
    with pytest.raises(ValueError, match="company or year"):
        store.read(meta["report_id"], "b" * 64, {**meta, "year": "2020"})
    with (tmp_path / "pages.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"modified": True}) + "\n")
    with pytest.raises(ValueError, match="changed"):
        store.read(meta["report_id"], "b" * 64, meta)
    manifest["pages_file"] = "../another-report.jsonl"
    write_json(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="inside"):
        RecoveredSources([tmp_path / "manifest.json"])


def test_retained_archive_rows_cannot_be_forged_with_a_new_overlay_hash(tmp_path):
    meta, manifest = bundle(tmp_path)
    page = json.loads((tmp_path / "pages.jsonl").read_text(encoding="utf-8"))
    original = {**page, "rows": [{"type": "excel", "text": "现金 | 100.00"}]}
    page.update(rows=list(original["rows"]), extraction={
        "method": "archive_text", "layout": "plain",
        "pdf_sha256": "a" * 64, "original_text_sha256": "b" * 64})

    def save():
        write_jsonl(tmp_path / "pages.jsonl", [page])
        manifest["pages_sha256"] = hashlib.sha256((tmp_path / "pages.jsonl").read_bytes()).hexdigest()
        write_json(tmp_path / "manifest.json", manifest)
        return RecoveredSources([tmp_path / "manifest.json"])

    store = save()
    assert store.read(meta["report_id"], "b" * 64, meta, original_pages=[original])[0][0]["rows"] == original["rows"]
    with pytest.raises(ValueError, match="Retained archive"):
        store.read(meta["report_id"], "b" * 64, meta)
    page["rows"] = [{"type": "excel", "text": "现金 | 1000.00"}]
    with pytest.raises(ValueError, match="Retained archive"):
        save().read(meta["report_id"], "b" * 64, meta, original_pages=[original])


def test_catalog_pins_source_versions_and_rejects_conflicting_report_entries(tmp_path):
    meta, manifest = bundle(tmp_path)
    source = {"report_id": meta["report_id"], "manifest": "../manifest.json",
              "manifest_sha256": hashlib.sha256((tmp_path / "manifest.json").read_bytes()).hexdigest()}
    catalog = tmp_path / "config/sources.json"
    data = {"format": "ragrag-recovery-catalog-v1", "sources": [source]}
    write_json(catalog, data)
    assert load_recovery_catalog(catalog) == [(tmp_path / "manifest.json").resolve()]
    data["sources"].append(dict(source))
    write_json(catalog, data)
    with pytest.raises(ValueError, match="duplicated"):
        load_recovery_catalog(catalog)
    data["sources"].pop()
    write_json(catalog, data)
    manifest["pages_sha256"] = "c" * 64
    write_json(tmp_path / "manifest.json", manifest)
    with pytest.raises(ValueError, match="manifest changed"):
        load_recovery_catalog(catalog)
