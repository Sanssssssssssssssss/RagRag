"""Company routing, two retrieval granularities, page fusion and reranking."""

import re
import time

from haystack import Document, Pipeline, component

from ragrag.query_views import repeated_list_views
from ragrag.retrieval import ChineseBM25Retriever, RetrievalSystem, resolve_report_scope
from ragrag.structure import page_rank_fusion, parent_page_map


@component
class ChildRetriever:
    def __init__(self, system):
        self.system = system

    @component.output_types(documents=list[Document])
    def run(self, query: str, report_id: str = ""):
        return {"documents": self.system.search(query, report_id=report_id)}


@component
class PageFusion:
    def __init__(self, parents, top_k=48, weights=None, k=30):
        self.parents, self.top_k = parents, top_k
        self.weights, self.k = weights or [0.4, 0.35, 0.25], k

    @component.output_types(documents=list[Document])
    def run(self, child_documents: list[Document], table_documents: list[Document],
            page_documents: list[Document]):
        return {"documents": page_rank_fusion(
            [child_documents, table_documents, page_documents], self.parents,
            weights=self.weights, k=self.k, top_k=self.top_k,
        )}


def fuse_candidates(branches, parents, candidate):
    """Shared online/offline fusion; each variant contains child/table/page hits."""
    depth = candidate.get("branch_depth", 80)
    pool = candidate.get("pool_size", 48)
    active = branches if candidate.get("rewrite") else branches[:1]
    fused = [page_rank_fusion(
        [docs[:depth] for docs in variant], parents,
        weights=candidate.get("branch_weights", [0.4, 0.35, 0.25]),
        k=candidate.get("rrf_k", 30), top_k=pool,
    ) for variant in active]
    return page_rank_fusion(
        fused, parents,
        weights=[candidate.get("original_weight", 2.0)] + [1.0] * (len(fused) - 1),
        k=candidate.get("query_rrf_k", 30), top_k=pool,
    )


def strip_entities(question, report_meta):
    text = question
    for alias in (report_meta["company_full"], report_meta["company"], report_meta["stock_code"]):
        if alias:
            text = re.sub(r"\s*".join(re.escape(char) for char in alias), "", text)
    text = re.sub(r"(?:19|20)\d{2}年?", "", text)
    return text.strip("：: ，,。?？")


def fuse_query_views(core, original, parents, *, pool_size=48):
    """Fuse views while retaining up to two original-query pages in the first eight."""
    fused = page_rank_fusion([core, original], parents, weights=[8, 1], k=30,
                            top_k=max(pool_size, len(core)+len(original)))
    head_size = min(8, pool_size, len(fused))
    reserved = list(dict.fromkeys(d.meta["page_id"] for d in original))[:min(2, head_size)]
    selected = set(reserved)
    for doc in fused:
        if len(selected) >= head_size:
            break
        selected.add(doc.meta["page_id"])
    head = [doc for doc in fused if doc.meta["page_id"] in selected]
    rest = [doc for doc in fused if doc.meta["page_id"] not in selected]
    # Retained full-query pages carry their full-query snippets first.
    original_by_page = {doc.meta["page_id"]: doc for doc in original}
    for doc in head:
        if doc.meta["page_id"] in reserved:
            snippets = original_by_page[doc.meta["page_id"]].meta.get("retrieval_snippets", [])
            doc.meta["retrieval_snippets"] = list(dict.fromkeys(
                snippets+doc.meta.get("retrieval_snippets", [])))[:2]
    fused_head_ids = {doc.meta["page_id"] for doc in fused[:head_size]}
    return (head+rest)[:pool_size], {"original_reserved_pages": reserved,
                                   "head_size": head_size,
                                   "fusion_head_pages_displaced": sorted(fused_head_ids-selected)}


class MultiStageRetriever:
    def __init__(self, documents, annotated_pages, candidate, config, embeddings,
                 *, dense_documents=None, reranker=None, planner=None, shared_store=None):
        self.candidate, self.reranker, self.planner = candidate, reranker, planner
        if candidate.get("query_views", "none") not in {"none", "repeated-fields"}:
            raise ValueError("Unknown query view policy")
        self.parents = parent_page_map(annotated_pages)
        child_config = {
            "method": candidate.get("child_method", "dense"), "scope": False,
            "k1": candidate.get("k1", 1.2), "b": candidate.get("b", 0.35),
            "retrieval_top_k": candidate.get("branch_depth", 80), "fusion_weights": [0.5, 0.5],
        }
        self.child = RetrievalSystem(dense_documents or documents, child_config, config, embeddings,
                                     shared_store=shared_store)
        self.reports = self.child.reports
        self.pipeline = Pipeline()
        self.pipeline.add_component("child", ChildRetriever(self.child))
        self.pipeline.add_component("tables", ChineseBM25Retriever(
            documents, k1=1.2, b=0.35, top_k=candidate.get("branch_depth", 80),
        ))
        self.pipeline.add_component("page", ChineseBM25Retriever(
            list(self.parents.values()), k1=1.2, b=0.35, top_k=candidate.get("branch_depth", 80),
        ))
        self.pipeline.add_component("page_fusion", PageFusion(self.parents, candidate.get("pool_size", 48)))
        self.pipeline.connect("child.documents", "page_fusion.child_documents")
        self.pipeline.connect("tables.documents", "page_fusion.table_documents")
        self.pipeline.connect("page.documents", "page_fusion.page_documents")
        self.last_trace = {}

    def recall_branches(self, question, report_id=""):
        started = time.perf_counter()
        if not report_id:
            report_id = resolve_report_scope(question, self.reports)
        query = strip_entities(question, self.reports[report_id]) if report_id else question
        variants = [query]
        if self.candidate.get("rewrite"):
            if self.planner is None:
                raise ValueError("Query expansion requires a planner")
            variants.extend(self.planner.plan(question)["queries"])
        variants = list(dict.fromkeys(variants))
        branches = []
        for variant in variants:
            inputs = {key: {"query": variant, "report_id": report_id} for key in ("child", "tables", "page")}
            outputs = self.pipeline.run(inputs, include_outputs_from={"child", "tables", "page"})
            branches.append([outputs[key]["documents"] for key in ("child", "tables", "page")])
        self.last_trace = {"report_id": report_id, "query_variants": variants,
                           "candidate_ms": (time.perf_counter() - started) * 1000}
        return branches

    def candidate_search(self, question, report_id=""):
        started = time.perf_counter()
        branches = self.recall_branches(question, report_id)
        documents = fuse_candidates(branches, self.parents, self.candidate)
        if self.candidate.get("query_views") == "repeated-fields":
            original_trace = dict(self.last_trace)
            view = repeated_list_views(question)
            if view["applied"]:
                core_branches = self.recall_branches(view["core"], original_trace["report_id"])
                core = fuse_candidates(core_branches, self.parents, self.candidate)
                documents, retention = fuse_query_views(core, documents, self.parents,
                                                        pool_size=self.candidate.get("pool_size", 48))
                view["core_query_variants"] = self.last_trace["query_variants"]
                view["weights"] = {"core": 8, "original": 1}
                view["retention"] = retention
            self.last_trace = {**original_trace, "query_views": view}
        self.last_trace.update(candidate_pages=len(documents),
                               candidate_ms=(time.perf_counter() - started) * 1000)
        return documents

    def search(self, question, report_id=""):
        documents = self.candidate_search(question, report_id=report_id)
        if self.candidate.get("rerank"):
            if self.reranker is None:
                raise ValueError("A reranked candidate requires a cross-encoder")
            started = time.perf_counter()
            documents = self.reranker.run(
                query=question, documents=documents, blend=self.candidate.get("blend", 0.0),
            )["documents"]
            self.last_trace["rerank_ms"] = (time.perf_counter() - started) * 1000
        return documents

    def close(self):
        self.child.close()
