"""Compare current retrieval evidence with an immutable completed experiment."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

from haystack import Document

from ragrag.archive import ArchiveRetriever
from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.settings import ROOT


def evidence_identity(documents):
    return [{"id": doc.id, "page_id": doc.meta["page_id"], "content": doc.content, "score": doc.score}
            for doc in documents]


def run(args):
    reference = ROOT / args.reference
    rows = read_jsonl(reference)
    commitment = json.loads((reference.parent / "commitment.json").read_text(encoding="utf-8"))
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve previous compatibility receipts")
    if len({row["id"] for row in rows}) != len(rows) or any(row.get("error") for row in rows):
        raise ValueError("Reference must be a complete, error-free retrieval inventory")
    runtime_path = ROOT / args.reference_runtime
    runtime_receipt = json.loads((runtime_path / "runtime.json").read_text(encoding="utf-8"))
    source_identity = {}
    for name in ("generation.py", "settings.py", "cleaning.py", "evidence.py", "table_context.py"):
        relative = "src/ragrag/" + name
        expected = runtime_receipt["source_files"][relative]
        if hashlib.sha256((runtime_path / relative).read_bytes()).hexdigest() != expected:
            raise ValueError("Reference source was modified")
        actual = hashlib.sha256((Path(__file__).resolve().parents[1] / relative).read_bytes()).hexdigest()
        source_identity[relative] = {"reference": expected, "current": actual, "identical": actual == expected}
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    retriever = ArchiveRetriever(
        aliases_path=ROOT / commitment["alias_catalog"], candidate=commitment["candidate"],
        preserve_numeric_tokens=commitment["repair_numbers"], edge_policy=commitment["edge_policy"],
        max_loaded_reports=commitment["max_loaded_reports"])
    results = []
    try:
        if fingerprint(retriever.archive.alias_manifest) != commitment["alias_catalog_hash"]:
            raise ValueError("Alias catalog differs from the committed retrieval")
        for index, row in enumerate(rows, 1):
            current = retriever.search(row["question"])
            saved = [Document.from_dict(item) for item in row["documents"]]
            old_hash, new_hash = fingerprint(evidence_identity(saved)), fingerprint(evidence_identity(current))
            results.append({
                "id": row["id"], "reference_evidence_hash": old_hash, "current_evidence_hash": new_hash,
                "identical": old_hash == new_hash,
                "source_hash_identical": retriever.last_trace["source_sha256"] == row["trace"]["source_sha256"],
                "report_scope_identical": retriever.last_trace["report_id"] == row["trace"]["report_id"],
            })
            if index % 50 == 0 or index == len(rows):
                print(json.dumps({"checked": index, "total": len(rows)}), flush=True)
    finally:
        retriever.close()
    passed = all(row["identical"] and row["source_hash_identical"] and row["report_scope_identical"]
                 for row in results) and all(item["identical"] for item in source_identity.values())
    write_json(output, {
        "reference_file": args.reference, "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "reference_runtime": args.reference_runtime, "questions": len(results), "passed": passed,
        "identical_evidence": sum(row["identical"] for row in results),
        "request_source_identity": source_identity, "observations": results,
        "boundary": "Exact retrieval IDs, order, content and scores, original bytes, and request-producing "
                    "source hashes. No answer generation or factual-accuracy claim. Uses existing rerank caches.",
    })
    if not passed:
        raise AssertionError("Current retrieval or request-producing source differs from the frozen reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", required=True)
    parser.add_argument("--reference-runtime", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
