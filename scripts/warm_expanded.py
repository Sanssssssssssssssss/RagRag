"""Build the shared vector index once for baseline and advanced retrieval."""

import logging

from ragrag.artifacts import fingerprint, read_jsonl
from ragrag.cleaning import build_chunks
from ragrag.embedding import EmbeddingService
from ragrag.retrieval import open_vector_store
from ragrag.settings import ROOT

logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
pages = read_jsonl(ROOT / "data/prepared/cfqa-v2/pages.jsonl")
documents, _ = build_chunks(pages, {"clean": True, "chunk_chars": 800, "overlap": 120})
service = EmbeddingService()
try:
    store = open_vector_store(documents, service, fingerprint([doc.id for doc in documents]), 1024)
    print({"documents": store.count_documents(), "remote_texts": service.remote_texts,
           "cache_hits": service.cache_hits}, flush=True)
    store.close()
finally:
    service.close()
