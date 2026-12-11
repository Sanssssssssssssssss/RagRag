"""Metadata-routed report retrieval with bounded in-memory report indexes."""

import json
import re
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from ragrag.advanced import MultiStageRetriever
from ragrag.artifacts import fingerprint
from ragrag.cleaning import build_chunks
from ragrag.prepare import archive_name, parse_report, report_metadata
from ragrag.query_focus import focus_query
from ragrag.recovered_sources import RecoveredSources
from ragrag.report_scope import ReportScope, normalize_query
from ragrag.reranking import CachedReranker
from ragrag.retrieval import resolve_report_scope
from ragrag.settings import ROOT
from ragrag.source_quality import report_quality
from ragrag.structure import structured_chunks

ARCHIVE_CANDIDATE = {
    "name": "report_scoped_strict_blend30", "stage": "advanced", "child_method": "bm25",
    "rewrite": False, "rerank": True, "blend": .3, "pool_size": 48, "branch_depth": 80,
    "branch_weights": [.4, .35, .25], "rrf_k": 30, "query_rrf_k": 30, "original_weight": 2.,
}


class ReportParseError(ValueError):
    """A report with malformed records must not be silently indexed as complete."""


class PageSelectionError(ValueError):
    """An explicit physical PDF page request cannot be fulfilled."""


class ScopeConfirmationError(ValueError):
    """The selected company does not match the current question's suggestions."""


def requested_pdf_pages(question):
    matches = list(re.finditer(
        r"(?:(PDF)\s*第?\s*|第\s*)(\d+)(?:\s*[-~至到]\s*(\d+))?\s*页", question, re.I))
    explicit = [match for match in matches if match[1] and not re.search(
        r"不要|不是|无需|而非|别看", question[max(0, match.start() - 6):match.start()])]
    if not explicit:
        return []
    if re.search(r"印刷|纸质|页脚", question) or any(
            match.start() < explicit[0].start() and not match[1] for match in matches):
        raise PageSelectionError("请统一指定实际 PDF 页码，避免与印刷或其他页码混用。")
    pages = []
    for match in matches:
        if re.search(r"不要|不是|无需|而非|别看", question[max(0, match.start() - 6):match.start()]):
            continue
        first, last = int(match[2]), int(match[3] or match[2])
        if first < 1 or last < first or last - first >= 8:
            raise PageSelectionError("实际 PDF 页码必须大于零，一次最多读取八页。")
        pages.extend(number for number in range(first, last + 1) if number not in pages)
        if len(pages) > 8:
            raise PageSelectionError("一次最多读取八个实际 PDF 页面。")
    return pages


class ReportArchive:
    def __init__(self, path=None, *, aliases_path=None, recovered_manifests=()):
        self.path = path or ROOT / "data/raw/alltxt.zip"
        self.recovered = RecoveredSources(recovered_manifests)
        self.archive = zipfile.ZipFile(self.path)
        self.reports, self.members = {}, {}
        identity = []
        for info in self.archive.infolist():
            metadata = report_metadata(archive_name(info))
            if metadata:
                # Match the dataset preparer's deterministic last-member policy.
                self.reports[metadata["report_id"]] = metadata
                self.members[metadata["report_id"]] = info
                identity.append([info.filename, info.CRC, info.file_size])
        self.catalog_identity = fingerprint(identity)
        self.alias_manifest = None
        self.scope = None
        self.last_scope = {}
        if aliases_path:
            try:
                manifest = json.loads(Path(aliases_path).read_text(encoding="utf-8"))
                if manifest["archive_identity"] != self.catalog_identity:
                    raise ValueError("Alias sources refer to another archive version")
                self.alias_manifest = manifest
                self.scope = ReportScope(self.reports, {
                    rid: report.get("aliases", []) for rid, report in manifest["reports"].items()})
            except Exception:
                self.archive.close()
                raise

    def resolve(self, question):
        if self.scope:
            self.last_scope = self.scope.resolve(question)
            return self.last_scope["report_id"]
        self.last_scope = {"policy": "filename_entities"}
        return resolve_report_scope(question, self.reports)

    def read(self, report_id):
        if report_id not in self.members:
            raise KeyError(f"Unknown report: {report_id}")
        pages, audit = parse_report(self.archive.read(self.members[report_id]), self.reports[report_id])
        if audit["parse_error_lines"]:
            raise ReportParseError(f"{report_id} has {len(audit['parse_error_lines'])} malformed source records")
        if not pages and report_id not in self.recovered.reports:
            raise ReportParseError(f"{report_id} has no readable pages")
        if self.alias_manifest:
            expected = self.alias_manifest["reports"].get(report_id, {}).get("source_sha256")
            if expected != audit["sha256"]:
                raise ReportParseError("Alias source hash differs from the loaded report")
        quality = report_quality(pages)
        if report_id in self.recovered.reports:
            audit["original_source_quality"] = quality
            pages, recovery = self.recovered.read(
                report_id, audit["sha256"], self.reports[report_id], original_pages=pages)
            audit["recovered_source"] = recovery
            quality = report_quality(pages)
        if quality["all_content_missing"]:
            raise ReportParseError(f"{report_id} has no source body text; original-PDF recovery is required")
        if quality["unreadable_character_mapping"]:
            raise ReportParseError(
                f"{report_id} has unresolved PDF character IDs and no readable Chinese body; "
                "original-PDF OCR recovery is required")
        audit["source_quality"] = quality
        return pages, audit

    def close(self):
        self.archive.close()


@dataclass
class LoadedReport:
    pages: list[dict]
    system: MultiStageRetriever
    source_audit: dict
    cleaning_audit: dict
    structure_audit: dict
    load_seconds: float


class ArchiveRetriever:
    """Sequential report-scoped RAG service; each loaded report has local BM25 statistics."""

    def __init__(self, archive_path=None, *, candidate=None, max_loaded_reports=2,
                 preserve_numeric_tokens=False, conservative_edges=False, context_policy="strict",
                 reranker=None, aliases_path=None, recovered_manifests=(), edge_policy=None,
                 chunk_chars=800, overlap=120, honor_pdf_page=False):
        if max_loaded_reports < 1:
            raise ValueError("At least one report cache slot is required")
        if type(chunk_chars) is not int or type(overlap) is not int or not 100 <= chunk_chars <= 8000:
            raise ValueError("Chunk characters must be an integer between 100 and 8000")
        if not 0 <= overlap < chunk_chars:
            raise ValueError("Overlap must be nonnegative and smaller than chunk characters")
        self.archive = ReportArchive(archive_path, aliases_path=aliases_path, recovered_manifests=recovered_manifests)
        self.candidate = {**ARCHIVE_CANDIDATE, **(candidate or {})}
        if self.candidate.get("rewrite") or self.candidate.get("child_method") != "bm25":
            raise ValueError("This archive path supports the frozen no-rewrite lexical candidate")
        self.max_loaded_reports = max_loaded_reports
        self.preserve_numeric_tokens = preserve_numeric_tokens
        self.conservative_edges = conservative_edges
        self.edge_policy = edge_policy or ("conservative" if conservative_edges else "legacy")
        self.context_policy = context_policy
        self.chunk_chars, self.overlap = chunk_chars, overlap
        self.honor_pdf_page = honor_pdf_page
        self.reranker = reranker
        self.owns_reranker = reranker is None and self.candidate["rerank"]
        if self.owns_reranker:
            self.reranker = CachedReranker()
        self.loaded = OrderedDict()
        self.last_trace = {}

    def _load(self, report_id):
        if report_id in self.loaded:
            self.loaded.move_to_end(report_id)
            return self.loaded[report_id], True
        started = time.perf_counter()
        pages, source_audit = self.archive.read(report_id)
        clean, cleaning_audit = build_chunks(pages, {
            "clean": True, "chunk_chars": self.chunk_chars, "overlap": self.overlap,
            "preserve_numeric_tokens": self.preserve_numeric_tokens,
            "conservative_edges": self.conservative_edges,
            "edge_policy": self.edge_policy,
        })
        structured, annotated, structure_audit = structured_chunks(
            pages, context_policy=self.context_policy, chunk_chars=self.chunk_chars, overlap=self.overlap)
        system = MultiStageRetriever(
            structured, annotated, self.candidate, {"retrieval_top_k": 80, "embedding_dimensions": 1024},
            None, dense_documents=clean, reranker=self.reranker)
        loaded = LoadedReport(pages, system, source_audit, cleaning_audit, structure_audit,
                              time.perf_counter() - started)
        self.loaded[report_id] = loaded
        while len(self.loaded) > self.max_loaded_reports:
            _, evicted = self.loaded.popitem(last=False)
            evicted.system.close()
        return loaded, False

    def search(self, question, report_id="", *, confirmed_report_id=""):
        started = time.perf_counter()
        question, query_processing = focus_query(question)
        focused_question = question
        question = normalize_query(question)
        format_normalized = question != focused_question
        if confirmed_report_id:
            if report_id or self.archive.scope is None:
                raise ScopeConfirmationError("Confirmation requires a source-bound company suggestion")
            try:
                scope = self.archive.scope.confirm(question, confirmed_report_id)
            except ValueError as error:
                raise ScopeConfirmationError(str(error)) from error
            question = scope["corrected_question"]
            self.archive.last_scope = scope
            resolved = scope["report_id"]
        else:
            resolved = report_id or self.archive.resolve(question)
        if not resolved:
            self.last_trace = {"status": "explicit_company_and_year_required",
                               "available_reports": len(self.archive.reports), "report_id": "",
                               "scope": self.archive.last_scope, "query_processing": query_processing}
            return []
        loaded, cache_hit = self._load(resolved)
        requested = requested_pdf_pages(question) if self.honor_pdf_page else []
        if requested:
            identifiers = [f"{resolved}:{number}" for number in requested]
            if any(identifier not in loaded.system.parents for identifier in identifiers):
                raise PageSelectionError("指定的实际 PDF 页码不存在，或该页没有可读取的正文。")
            documents = [loaded.system.parents[identifier] for identifier in identifiers]
            search_trace = {"retrieval_strategy": "explicit_physical_pdf_pages", "requested_pages": requested,
                            "candidate_pages": len(documents)}
        else:
            documents = loaded.system.search(question, report_id=resolved)
            search_trace = {**loaded.system.last_trace, "retrieval_strategy": "ranked_retrieval"}
        self.last_trace = {
            **search_trace, "status": "ok", "report_id": resolved,
            "available_reports": len(self.archive.reports), "loaded_reports": len(self.loaded),
            "loaded_pages": sum(len(report.pages) for report in self.loaded.values()),
            "report_memory_cache_hit": cache_hit, "report_load_seconds": 0. if cache_hit else loaded.load_seconds,
            "total_retrieval_seconds": time.perf_counter() - started,
            "source_sha256": loaded.source_audit["sha256"],
            "source_filename": self.archive.reports[resolved]["filename"],
            "source_quality": loaded.source_audit["source_quality"],
            "edge_policy": self.edge_policy,
            "query_format_normalized": format_normalized,
            "query_processing": query_processing,
            "effective_question": question,
            "chunk_chars": self.chunk_chars, "overlap": self.overlap,
            "recovered_source": loaded.source_audit.get("recovered_source"),
            "bm25_statistics": "within_report",
            "scope": self.archive.last_scope if not report_id else {"policy": "explicit_report_id"},
        }
        return documents

    def report_pages(self, report_id):
        loaded, _ = self._load(report_id)
        return {page["page_id"]: page for page in loaded.pages}

    def close(self):
        for report in self.loaded.values():
            report.system.close()
        self.loaded.clear()
        self.archive.close()
        if self.owns_reranker:
            self.reranker.close()
