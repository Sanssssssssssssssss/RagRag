import sqlite3

import httpx
import pytest
from haystack import Document

import ragrag.reranking as module
from ragrag.artifacts import fingerprint


def reranker(monkeypatch, tmp_path, handler, *, settings=None):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "record_usage", lambda row: None)
    monkeypatch.setattr(module, "provider_settings", lambda: {
        "EMBEDDING_BASE_URL": "https://example.invalid/compatible/v1", "EMBEDDING_API_KEY": "test",
        **(settings or {})})
    result = module.CachedReranker(workers=1)
    result.client.close()
    result.client = httpx.Client(transport=httpx.MockTransport(handler))
    return result


def test_hard_quota_stops_new_requests_but_cached_scores_work(monkeypatch, tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})

    scorer = reranker(monkeypatch, tmp_path, handler)
    cached = Document(content="cached evidence")
    key = fingerprint([scorer.identity, "question", cached.content])
    with sqlite3.connect(scorer.path) as db:
        db.execute("INSERT INTO scores VALUES (?,?)", (key, .8))
    try:
        with pytest.raises(httpx.HTTPStatusError):
            scorer.scores("question", [Document(content="new evidence")])
        with pytest.raises(module.RerankerUnavailable):
            scorer.scores("question", [Document(content="other evidence")])
        assert scorer.scores("question", [cached]) == [.8]
        assert len(calls) == 1
    finally:
        scorer.close()


def test_transient_rate_limit_retries_then_caches_by_content(monkeypatch, tmp_path):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429, json={"code": "rate_limit_exceeded"})
        return httpx.Response(200, json={"output": {"results": [{"index": 0, "relevance_score": .75}]},
                                        "usage": {"total_tokens": 20}})

    scorer = reranker(monkeypatch, tmp_path, handler)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    try:
        document = Document(content="same evidence")
        assert scorer.scores("question", [document]) == [.75]
        assert scorer.scores("question", [document]) == [.75]
        assert len(calls) == 2
    finally:
        scorer.close()


def test_project_cache_only_policy_preserves_hits_and_blocks_mixed_batch(monkeypatch, tmp_path):
    calls = []
    scorer = reranker(monkeypatch, tmp_path, lambda r: calls.append(r),
                      settings={"RAGRAG_CACHE_ONLY": "1"})
    cached = Document(content="cached evidence")
    key = fingerprint([scorer.identity, "question", cached.content])
    with sqlite3.connect(scorer.path) as db:
        db.execute("INSERT INTO scores VALUES (?,?)", (key, .8))
    try:
        assert scorer.scores("question", [cached]) == [.8]
        with pytest.raises(module.RerankCacheMiss, match="1 of 2"):
            scorer.scores("question", [cached, Document(content="missing evidence")])
        assert not calls
    finally:
        scorer.close()
