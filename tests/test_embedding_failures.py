import json
import sqlite3

import httpx
import numpy as np
import pytest
from openai import OpenAI, RateLimitError

import ragrag.embedding as module
from ragrag.artifacts import fingerprint


def service(monkeypatch, tmp_path, handler, *, settings=None, **kwargs):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "provider_settings", lambda: {
        "EMBEDDING_MODEL": "test-model", "EMBEDDING_API_KEY": "test",
        "EMBEDDING_BASE_URL": "https://example.invalid/v1",
        **(settings or {}),
    })
    result = module.EmbeddingService(dimensions=2, batch_size=1, workers=1, **kwargs)
    result.client.close()
    result.client = OpenAI(api_key="test", base_url="https://example.invalid/v1", max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return result


def test_hard_quota_stops_queued_requests_and_preserves_cached_vectors(monkeypatch, tmp_path):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(429, json={"error": {"code": "insufficient_quota", "message": "quota exhausted"}})

    embeddings = service(monkeypatch, tmp_path, handler)
    key = fingerprint([embeddings.identity, "cached"])
    with sqlite3.connect(embeddings.path) as db:
        db.execute("INSERT INTO vectors VALUES (?,?)", (key, np.array([1., 2.], dtype=np.float32).tobytes()))
    try:
        with pytest.raises((RateLimitError, module.EmbeddingQuotaExhausted)):
            embeddings.embed(["new 1", "new 2", "new 3"])
        assert len(requests) == 1
        assert embeddings.embed(["cached"]) == [[1., 2.]]
        with pytest.raises(module.EmbeddingQuotaExhausted):
            embeddings.embed(["new 4"])
        assert len(requests) == 1
    finally:
        embeddings.close()


def test_cache_only_miss_does_not_send_partial_remote_work(monkeypatch, tmp_path):
    requests = []
    embeddings = service(monkeypatch, tmp_path, lambda r: requests.append(r), cache_only=True)
    try:
        with pytest.raises(module.EmbeddingCacheMiss, match="2 of 2"):
            embeddings.embed(["one", "two"])
        assert not requests
    finally:
        embeddings.close()


def test_project_cache_only_policy_preserves_hits_and_blocks_mixed_batch(monkeypatch, tmp_path):
    requests = []
    embeddings = service(monkeypatch, tmp_path, lambda r: requests.append(r),
                         settings={"RAGRAG_CACHE_ONLY": "1"}, cache_only=False)
    key = fingerprint([embeddings.identity, "cached"])
    with sqlite3.connect(embeddings.path) as db:
        db.execute("INSERT INTO vectors VALUES (?,?)", (key, np.array([1., 2.], dtype=np.float32).tobytes()))
    try:
        assert embeddings.embed(["cached"]) == [[1., 2.]]
        with pytest.raises(module.EmbeddingCacheMiss, match="1 of 2"):
            embeddings.embed(["cached", "missing"])
        assert embeddings.remote_texts == 0
        assert not requests
    finally:
        embeddings.close()


def test_transient_rate_limit_retries_and_records_failed_attempt(monkeypatch, tmp_path):
    requests = []

    def handler(request):
        requests.append(request)
        if len(requests) == 1:
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded", "message": "slow down"}})
        return httpx.Response(200, json={
            "object": "list", "model": "test-model", "data": [
                {"object": "embedding", "index": 0, "embedding": [1., 2.]}],
            "usage": {"prompt_tokens": 3, "total_tokens": 3},
        })

    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    embeddings = service(monkeypatch, tmp_path, handler)
    try:
        assert embeddings.embed(["hello"]) == [[1., 2.]]
        assert len(requests) == 2
        assert embeddings.embed(["hello"]) == [[1., 2.]]
        assert len(requests) == 2
        ledger = [json.loads(line) for line in (tmp_path / "runs/api-usage.jsonl").read_text().splitlines()]
        assert ledger[0]["provider_code"] == "rate_limit_exceeded"
        assert ledger[0]["usage_unknown"]
        assert ledger[1]["usage"]["total_tokens"] == 3
    finally:
        embeddings.close()
