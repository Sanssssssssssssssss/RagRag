"""Provider embeddings with a persistent content-addressed cache and usage ledger."""

import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from haystack import component
from openai import APIConnectionError, APIStatusError, OpenAI

from ragrag.artifacts import fingerprint
from ragrag.settings import ROOT, provider_settings
from ragrag.usage import UsageLedger

_LEDGER_LOCK = threading.Lock()
_LEDGERS = {}


class EmbeddingCacheMiss(RuntimeError):
    """A cache-only experiment requested unavailable vectors."""


class EmbeddingQuotaExhausted(RuntimeError):
    """This service instance has already received a hard quota rejection."""


def provider_error_code(error):
    body = getattr(error, "body", None)
    if isinstance(body, dict):
        nested = body.get("error", body)
        if isinstance(nested, dict):
            return nested.get("code") or nested.get("type")
    return getattr(error, "code", None)


def record_usage(record: dict):
    key = (str(ROOT), os.getpid())
    with _LEDGER_LOCK:
        if key not in _LEDGERS:
            _LEDGERS[key] = UsageLedger(ROOT)
        writer = _LEDGERS[key]
    writer.record(record)


class EmbeddingService:
    def __init__(self, dimensions=1024, batch_size=10, workers=4, *, cache_only=False):
        self.settings = provider_settings()
        self.model = self.settings["EMBEDDING_MODEL"]
        self.dimensions, self.batch_size, self.workers = dimensions, batch_size, workers
        self.cache_only = cache_only or self.settings.get("RAGRAG_CACHE_ONLY") == "1"
        self._quota_exhausted = threading.Event()
        self.path = ROOT / ".cache/embeddings.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, value BLOB NOT NULL)")
        self.client = OpenAI(
            api_key=self.settings["EMBEDDING_API_KEY"], base_url=self.settings["EMBEDDING_BASE_URL"],
            timeout=90, max_retries=0,
        )
        self.identity = [self.model, self.settings["EMBEDDING_BASE_URL"], dimensions]
        self.cache_hits = self.remote_texts = 0

    def _batch(self, pairs):
        if self._quota_exhausted.is_set():
            raise EmbeddingQuotaExhausted("Embedding provider quota was exhausted; cached vectors remain usable")
        started = time.perf_counter()
        self.remote_texts += len(pairs)
        try:
            for attempt in range(3):
                if self._quota_exhausted.is_set():
                    raise EmbeddingQuotaExhausted("Embedding provider quota was exhausted")
                try:
                    response = self.client.embeddings.create(
                        model=self.model, input=[text for _, text in pairs],
                        dimensions=self.dimensions, encoding_format="float",
                    )
                    break
                except (APIConnectionError, APIStatusError) as error:
                    code = provider_error_code(error)
                    hard_quota = code == "insufficient_quota"
                    if hard_quota:
                        self._quota_exhausted.set()
                    status = getattr(error, "status_code", None)
                    retryable = (isinstance(error, APIConnectionError)
                                 or status in {408, 409, 429} or (status is not None and status >= 500))
                    record_usage({"kind": "embedding_request_error", "model": self.model,
                                  "texts": len(pairs), "attempt": attempt + 1, "status": "error",
                                  "error_type": type(error).__name__, "provider_code": code,
                                  "http_status": status, "usage_unknown": True})
                    if hard_quota or not retryable or attempt == 2:
                        raise
                    time.sleep(.5 * (2 ** attempt))
            vectors = [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
            if len(vectors) != len(pairs) or any(len(v) != self.dimensions for v in vectors):
                raise ValueError("Embedding response count or dimension mismatch")
            array = np.asarray(vectors, dtype=np.float32)
            if not np.isfinite(array).all():
                raise ValueError("Non-finite embedding")
            with sqlite3.connect(self.path, timeout=60) as db:
                db.executemany("INSERT OR REPLACE INTO vectors VALUES (?,?)",
                               [(key, vector.tobytes()) for (key, _), vector in zip(pairs, array, strict=True)])
            record_usage({"kind": "embedding", "model": self.model, "texts": len(pairs),
                          "usage": response.usage.model_dump(), "elapsed_s": time.perf_counter() - started,
                          "status": "success"})
            return [(key, vector) for (key, _), vector in zip(pairs, array, strict=True)]
        except Exception as error:
            record_usage({"kind": "embedding", "model": self.model, "texts": len(pairs),
                          "status": "error", "error_type": type(error).__name__})
            raise

    def embed(self, texts: list[str]) -> list[list[float]]:
        keys = [fingerprint([self.identity, text]) for text in texts]
        cached = {}
        with sqlite3.connect(self.path) as db:
            for start in range(0, len(keys), 400):
                batch = keys[start:start + 400]
                placeholders = ",".join("?" for _ in batch)
                for key, value in db.execute(f"SELECT key,value FROM vectors WHERE key IN ({placeholders})", batch):
                    cached[key] = np.frombuffer(value, dtype=np.float32)
        self.cache_hits += sum(key in cached for key in keys)
        missing = dict((key, text) for key, text in zip(keys, texts, strict=True) if key not in cached)
        if missing and self.cache_only:
            raise EmbeddingCacheMiss(f"{len(missing)} of {len(texts)} requested texts lack cached vectors")
        if missing and self._quota_exhausted.is_set():
            raise EmbeddingQuotaExhausted("Embedding provider quota was exhausted; restore quota before restarting")
        pairs = list(missing.items())
        batches = [pairs[i:i + self.batch_size] for i in range(0, len(pairs), self.batch_size)]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(self._batch, batch) for batch in batches]
            for number, future in enumerate(as_completed(futures), 1):
                cached.update(future.result())
                if len(batches) > 20 and number % 50 == 0:
                    print(json.dumps({"embedding_batches": number, "total": len(batches)}), flush=True)
        return [cached[key].tolist() for key in keys]

    def close(self):
        self.client.close()


@component
class CachedQueryEmbedder:
    def __init__(self, service: EmbeddingService):
        self.service = service

    @component.output_types(embedding=list[float])
    def run(self, text: str):
        return {"embedding": self.service.embed([text])[0]}
