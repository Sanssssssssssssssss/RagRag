"""Haystack pipelines using Chinese BM25S and the official Qdrant integration."""

import inspect
import json
import logging
import re
import shutil
import tempfile
import time
from dataclasses import replace
from functools import lru_cache

import bm25s
import jieba
import numpy as np
from haystack import Document, Pipeline, component
from haystack.components.joiners import DocumentJoiner
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from ragrag.artifacts import fingerprint, write_json
from ragrag.embedding import CachedQueryEmbedder, EmbeddingService
from ragrag.settings import ROOT

jieba.setLogLevel(logging.WARNING)


@lru_cache(maxsize=20000)
def tokens(text: str) -> tuple[str, ...]:
    return tuple(token.lower() for token in jieba.cut_for_search(text)
                 if re.search(r"[\w\u4e00-\u9fff]", token))


def resolve_report_scope(question: str, reports: dict[str, dict]) -> str:
    """Resolve only explicit query entities, never benchmark gold labels."""
    years = set(re.findall(r"(?:19|20)\d{2}", question))
    if len(years) != 1:
        return ""
    normalized = re.sub(r"\*?ST", "", question, flags=re.I).lower()
    matches = []
    for report_id, meta in reports.items():
        aliases = (meta["company"], meta["company_full"], meta["stock_code"])
        if meta["year"] in years and any(
            re.sub(r"^\*?ST", "", alias, flags=re.I).lower() in normalized for alias in aliases
        ):
            matches.append(report_id)
    return matches[0] if len(matches) == 1 else ""


@component
class ChineseBM25Retriever:
    def __init__(self, documents: list[Document], k1=1.5, b=0.75, top_k=30, cache_dir=None):
        self.documents, self.top_k = documents, top_k
        cache_root = cache_dir or ROOT / ".cache/bm25"
        cache_root.mkdir(parents=True, exist_ok=True)
        identity = fingerprint([
            "bm25-cache-v1", bm25s.__version__, jieba.__version__, inspect.getsource(tokens),
            k1, b, [(doc.id, doc.content) for doc in documents],
        ])
        path = cache_root / identity
        self.cache_hit = path.exists()
        if self.cache_hit:
            self.index = bm25s.BM25.load(str(path), mmap=True, load_corpus=False, show_progress=False)
        else:
            self.index = bm25s.BM25(k1=k1, b=b)
            self.index.index([list(tokens(doc.content or "")) for doc in documents], show_progress=False)
            temporary = type(path)(tempfile.mkdtemp(prefix="building-", dir=cache_root))
            try:
                self.index.save(str(temporary), show_progress=False)
                try:
                    temporary.rename(path)
                except FileExistsError:
                    pass  # Another process published this same immutable index.
            finally:
                if temporary.exists():
                    assert temporary.resolve().parent == cache_root.resolve()
                    shutil.rmtree(temporary)

    @component.output_types(documents=list[Document])
    def run(self, query: str, report_id: str = "", top_k: int | None = None):
        count = min(top_k or self.top_k, len(self.documents))
        mask = None
        if report_id:
            mask = np.array([doc.meta["report_id"] == report_id for doc in self.documents], dtype=np.float32)
        indices, scores = self.index.retrieve(
            [list(tokens(query))], k=count, show_progress=False, weight_mask=mask,
        )
        result = []
        for index, score in zip(indices[0], scores[0], strict=True):
            doc = self.documents[int(index)]
            if float(score) > 0 and (not report_id or doc.meta["report_id"] == report_id):
                result.append(replace(doc, score=float(score)))
        return {"documents": result}


def open_vector_store(documents, embeddings, data_identity, dimensions):
    index_key = fingerprint([data_identity, embeddings.identity])[:20]
    path = ROOT / "data/indexes" / index_key
    path.mkdir(parents=True, exist_ok=True)
    store = QdrantDocumentStore(
        path=str(path / "qdrant"), index="chunks", embedding_dim=dimensions,
        similarity="cosine", return_embedding=False, progress_bar=False,
    )
    expected_ids = {doc.id for doc in documents}
    manifest = path / "manifest.json"
    if manifest.exists():
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved["document_ids_hash"] != fingerprint(sorted(expected_ids)):
            raise ValueError("Index manifest disagrees with the document set")
        if store.count_documents() == len(documents):
            return store
    started = time.perf_counter()
    for start in range(0, len(documents), 200):
        batch = documents[start:start + 200]
        vectors = embeddings.embed([doc.content for doc in batch])
        store.write_documents(
            [replace(doc, embedding=vector) for doc, vector in zip(batch, vectors, strict=True)],
            policy=DuplicatePolicy.OVERWRITE,
        )
    if store.count_documents() != len(documents):
        raise ValueError("Persisted index count differs from corpus")
    write_json(manifest, {"document_ids_hash": fingerprint(sorted(expected_ids)),
                         "documents": len(documents), "embedding_model": embeddings.model,
                         "dimensions": dimensions, "index_seconds": time.perf_counter() - started})
    return store


class RetrievalSystem:
    def __init__(self, documents, candidate, settings, embeddings: EmbeddingService | None = None,
                 shared_store=None):
        self.candidate, self.settings = candidate, settings
        self.reports = {doc.meta["report_id"]: doc.meta for doc in documents}
        top_k = candidate.get("retrieval_top_k", settings["retrieval_top_k"])
        self.pipeline = Pipeline()
        self.store = shared_store
        self.owns_store = False
        method = candidate["method"]
        if method in {"bm25", "hybrid"}:
            self.pipeline.add_component("lexical", ChineseBM25Retriever(
                documents, k1=candidate["k1"], b=candidate["b"], top_k=top_k,
            ))
        if method in {"dense", "hybrid"}:
            if embeddings is None:
                raise ValueError("Dense retrieval requires embeddings")
            if self.store is None:
                self.store = open_vector_store(
                    documents, embeddings, fingerprint([doc.id for doc in documents]),
                    settings["embedding_dimensions"],
                )
                self.owns_store = True
            self.pipeline.add_component("embedder", CachedQueryEmbedder(embeddings))
            self.pipeline.add_component("dense", QdrantEmbeddingRetriever(
                document_store=self.store, top_k=top_k,
            ))
            self.pipeline.connect("embedder.embedding", "dense.query_embedding")
        if method == "hybrid":
            self.pipeline.add_component("fusion", DocumentJoiner(
                join_mode="reciprocal_rank_fusion", top_k=top_k,
                weights=candidate.get("fusion_weights"),
            ))
            self.pipeline.connect("lexical.documents", "fusion.documents")
            self.pipeline.connect("dense.documents", "fusion.documents")

    def search(self, question: str, report_id: str = "") -> list[Document]:
        if self.candidate.get("scope") and not report_id:
            report_id = resolve_report_scope(question, self.reports)
        method = self.candidate["method"]
        inputs = {}
        if method in {"bm25", "hybrid"}:
            inputs["lexical"] = {"query": question, "report_id": report_id}
        if method in {"dense", "hybrid"}:
            inputs["embedder"] = {"text": question}
            inputs["dense"] = {"filters": (
                {"field": "meta.report_id", "operator": "==", "value": report_id}
                if report_id else None
            )}
        result = self.pipeline.run(inputs)
        output = "fusion" if method == "hybrid" else "dense" if method == "dense" else "lexical"
        return result[output]["documents"]

    def close(self):
        if self.owns_store:
            self.store.close()
