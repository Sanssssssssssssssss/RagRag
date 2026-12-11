"""Dedicated cross-encoder relevance scoring with a persistent pair cache."""

import math
import re
import sqlite3
import threading
import time
from dataclasses import replace
from urllib.parse import urlsplit

import httpx
from haystack import Document, component

from ragrag.artifacts import fingerprint
from ragrag.embedding import record_usage
from ragrag.settings import ROOT, provider_settings

INSTRUCTION = (
    "Given a Chinese annual-report question, retrieve evidence that directly answers it. "
    "Match company, reporting year, accounting scope, metric, unit and causal relationship. "
    "Distinguish parent-company statements from consolidated statements."
)


class RerankerUnavailable(RuntimeError):
    """A non-transient provider rejection stopped new requests in this instance."""


class RerankCacheMiss(RerankerUnavailable):
    """Cache-only retrieval requested unavailable query/document scores."""


def rerank_text(document, limit=2200, *, query="", mode="legacy"):
    text = document.content or ""
    if mode not in {"legacy", "head", "query_windows"} or limit < 800:
        raise ValueError("Invalid reranking representation")
    if len(text) <= limit:
        return text
    if mode == "head":
        return text[:limit]
    if mode == "query_windows":
        from ragrag.cleaning import numeric_safe_span
        from ragrag.retrieval import tokens

        for key in ("company", "company_full", "stock_code"):
            query = query.replace(document.meta.get(key, ""), "")
        query = re.sub(r"(?:19|20)\d{2}年?", "", query)
        words = {word for word in tokens(query) if len(word) > 1
                 and word not in {"公司", "年报", "年度报告", "什么", "多少", "如何", "请问"}}
        if not words:
            return text[:limit]
        size = max(120, (limit - 400) // 3)
        windows = []
        for start in range(0, len(text), max(1, size - 100)):
            left, right = numeric_safe_span(text, start, min(len(text), start + size))
            segment = text[left:right]
            score = sum(1 + min(len(word), 8) / 8 for word in words if word in segment)
            windows.append((score, left, right))
        chosen = []
        for score, left, right in sorted(windows, key=lambda value: (-value[0], value[1])):
            if score <= 0 or left < 300 or any(left < b and right > a for a, b in chosen):
                continue
            candidate = "[页首]\n" + text[:300] + "\n" + "\n".join(
                f"[原文位置 {a}:{b}]\n{text[a:b]}" for a, b in sorted([*chosen, (left, right)]))
            if len(candidate) <= limit:
                chosen.append((left, right))
            if len(chosen) == 3:
                break
        if chosen:
            return "[页首]\n" + text[:300] + "\n" + "\n".join(
                f"[原文位置 {a}:{b}]\n{text[a:b]}" for a, b in sorted(chosen))
        return text[:limit]
    snippets = document.meta.get("retrieval_snippets", [])
    if snippets:
        return (text[:350] + "\n[命中的原文片段]\n" + "\n".join(snippets))[:limit]
    return text[:limit]


def blend_ranks(documents, scores, blend):
    """Pure rank calculation, shared by replay and the serving path."""
    if not 0 <= blend <= 1 or len(documents) != len(scores):
        raise ValueError("Invalid blend or mismatched score count")
    if blend == 1:
        return documents
    order = sorted(range(len(documents)), key=lambda index: (-scores[index], index))
    rerank_ranks = {index: rank for rank, index in enumerate(order, 1)}
    combined = [
        replace(doc, score=(1 - blend) / (10 + rerank_ranks[index]) + blend / (10 + index + 1),
                meta={**doc.meta, "rerank_score": scores[index], "candidate_rank": index + 1})
        for index, doc in enumerate(documents)
    ]
    return sorted(combined, key=lambda doc: (-doc.score, doc.id))


@component
class CachedReranker:
    def __init__(self, workers=4, *, text_mode="legacy", text_limit=2200):
        settings = provider_settings()
        self.cache_only = settings.get("RAGRAG_CACHE_ONLY") == "1"
        self.model = settings.get("RERANK_MODEL", "qwen3-rerank")
        self.text_mode, self.text_limit = text_mode, text_limit
        base = urlsplit(settings["EMBEDDING_BASE_URL"])
        self.url = settings.get("RERANK_URL") or (
            f"{base.scheme}://{base.netloc}/api/v1/services/rerank/text-rerank/text-rerank"
        )
        self.path = ROOT / ".cache/rerank.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as database:
            database.execute("PRAGMA journal_mode=WAL")
            database.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, score REAL NOT NULL)")
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {settings['EMBEDDING_API_KEY']}"},
            timeout=90, limits=httpx.Limits(max_connections=workers, max_keepalive_connections=workers),
        )
        self.identity = [self.model, self.url, INSTRUCTION]
        self._blocked = threading.Event()

    def scores(self, query, documents):
        query = query[:400]
        texts = [rerank_text(doc, self.text_limit, query=query, mode=self.text_mode) for doc in documents]
        keys = [fingerprint([self.identity, query, text]) for text in texts]
        cached = {}
        with sqlite3.connect(self.path, timeout=60) as database:
            for key in keys:
                row = database.execute("SELECT score FROM scores WHERE key=?", (key,)).fetchone()
                if row:
                    cached[key] = row[0]
        missing = list(dict.fromkeys(key for key in keys if key not in cached))
        if missing and self.cache_only:
            raise RerankCacheMiss(f"{len(missing)} of {len(keys)} requested pairs lack cached rerank scores")
        text_by_key = dict(zip(keys, texts, strict=True))
        for start in range(0, len(missing), 30):
            if self._blocked.is_set():
                raise RerankerUnavailable("Reranker quota or authorization is unavailable; cached pairs remain usable")
            batch = missing[start:start + 30]
            started = time.perf_counter()
            response = None
            for attempt in range(3):
                if self._blocked.is_set():
                    raise RerankerUnavailable("Reranker quota or authorization is unavailable")
                response = self.client.post(self.url, json={
                    "model": self.model,
                    "input": {"query": query, "documents": [text_by_key[key] for key in batch]},
                    "parameters": {"top_n": len(batch), "instruct": INSTRUCTION},
                })
                if not response.is_success:
                    try:
                        error_body = response.json()
                    except ValueError:
                        error_body = {}
                    if not isinstance(error_body, dict):
                        error_body = {}
                    nested = error_body.get("error", {})
                    code = error_body.get("code") or (nested.get("code") if isinstance(nested, dict) else None)
                    record_usage({"kind": "rerank_request_error", "model": self.model, "status": "error",
                                  "http_status": response.status_code, "provider_code": code,
                                  "attempt": attempt + 1, "usage_unknown": True})
                    if code == "insufficient_quota" or response.status_code in {401, 403}:
                        self._blocked.set()
                        break
                if response.status_code not in (429, 500, 502, 503, 504):
                    break
                if attempt < 2:
                    time.sleep(1 + attempt)
            if not response.is_success:
                record_usage({"kind": "rerank", "model": self.model, "status": "error",
                              "http_status": response.status_code})
                response.raise_for_status()
            body = response.json()
            results = body["output"]["results"]
            if len(results) != len(batch) or {row["index"] for row in results} != set(range(len(batch))):
                raise ValueError("Reranker returned incomplete or duplicate document indices")
            for row in results:
                score = float(row["relevance_score"])
                if not math.isfinite(score):
                    raise ValueError("Non-finite rerank score")
                cached[batch[row["index"]]] = score
            with sqlite3.connect(self.path, timeout=60) as database:
                database.executemany("INSERT OR REPLACE INTO scores VALUES (?,?)",
                                     [(key, cached[key]) for key in batch])
            record_usage({"kind": "rerank", "model": self.model, "documents": len(batch),
                          "usage": body.get("usage", {}), "elapsed_s": time.perf_counter() - started,
                          "status": "success"})
        return [cached[key] for key in keys]

    @component.output_types(documents=list[Document])
    def run(self, query: str, documents: list[Document], blend: float = 0.0):
        if not documents:
            return {"documents": []}
        if blend == 1:
            return {"documents": documents}
        scores = self.scores(query, documents)
        return {"documents": blend_ranks(documents, scores, blend)}

    def close(self):
        self.client.close()
