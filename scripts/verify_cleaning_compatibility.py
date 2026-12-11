"""Check legacy chunk IDs, contents and metadata against the retained source."""

import importlib.util
import json

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.cleaning import build_chunks
from ragrag.settings import ROOT


def run():
    spec = importlib.util.spec_from_file_location(
        "retained_cleaning", ROOT / "runs/longrun-20261021/baseline-runtime/src/ragrag/cleaning.py")
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    config = {"clean": True, "chunk_chars": 800, "overlap": 120}
    records = {}
    for dataset in ("cfqa-v3", "cfqa-v4"):
        pages = read_jsonl(ROOT / "data/prepared" / dataset / "pages.jsonl")
        before, _ = old.build_chunks(pages, config)
        after, _ = build_chunks(pages, config)
        before_hash = fingerprint([doc.to_dict() for doc in before])
        after_hash = fingerprint([doc.to_dict() for doc in after])
        if before_hash != after_hash:
            raise AssertionError(f"Default cleaning changed on {dataset}")
        records[dataset] = {"pages": len(pages), "chunks": len(after), "hash": after_hash, "exact_parity": True}
    write_json(ROOT / "runs/longrun-20261021/cleaning-default-parity-v2.json", records)
    print(json.dumps(records), flush=True)


if __name__ == "__main__":
    run()
