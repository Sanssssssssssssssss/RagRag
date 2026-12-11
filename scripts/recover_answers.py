"""One uniform post-test recovery pass; preserve all original answers and retrieval."""

import argparse
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from haystack import Document

from ragrag.artifacts import read_jsonl, write_json, write_jsonl
from ragrag.experiment import code_fingerprint
from ragrag.generation import AnswerGenerator
from ragrag.metrics import answer_metrics
from ragrag.settings import ROOT


def recover(name):
    root = ROOT / "runs" / name
    output = root / "answer-recovery"
    output.mkdir(exist_ok=False)
    commitment = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    config = commitment["config"]
    with zipfile.ZipFile(root / "source.zip") as archive:
        before = {str(Path(item)): archive.read(item).decode("utf-8").replace("\r\n", "\n")
                  for item in archive.namelist()}
    after = {str(path.relative_to(ROOT)): path.read_text(encoding="utf-8")
             for path in (ROOT / "src").rglob("*.py")}
    changed = sorted(key for key in before.keys() | after.keys() if before.get(key) != after.get(key))
    if changed != [str(Path("src/ragrag/generation.py"))]:
        raise ValueError(f"Unexpected source changes: {changed}")
    receipt = {
        "policy": "Keep all successful first-pass answers. Retry each LengthFinishReasonError once at 8192 tokens with identical frozen evidence and prompt. No retrieval changes.",
        "boundary": "Post-test reliability repair, not a fresh held-out estimate. Original metrics remain primary.",
        "original_code_hash": commitment["code_hash"], "recovery_code_hash": code_fingerprint(),
        "changed_source_files": changed, "configs": {},
    }
    write_json(output / "manifest.json", receipt)
    with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in (ROOT / "src").rglob("*.py"):
            archive.write(path, path.relative_to(ROOT))
    data = ROOT / "data/prepared" / config["dataset"]
    queries = {row["id"]: row for row in read_jsonl(data / "test.jsonl")}
    pages = {row["page_id"]: row for row in read_jsonl(data / "pages.jsonl")}
    for path in sorted(root.glob("*/answers.jsonl")):
        original = read_jsonl(path)
        recovered = {row["id"]: row for row in original}
        pending = [row["id"] for row in original if row.get("error") == "LengthFinishReasonError"]
        retrieval = {row["id"]: row for row in read_jsonl(path.with_name("test.jsonl"))}

        def generate(key):
            query = queries[key]
            documents = [Document.from_dict(row) for row in retrieval[key]["documents"]]
            generator = AnswerGenerator(8192, retry_on_length=False)
            try:
                answer = generator.answer(query["question"], documents, pages=pages,
                                          top_k=config["context_top_k"], expand_pages=True, capture_evidence=True)
                return {"id": key, "question": query["question"], "reference_answer": query["answer"],
                        "gold_pages": query["gold_pages"], **answer,
                        "first_pass_error": "LengthFinishReasonError",
                        "metrics": answer_metrics(answer["answer"], query["answer"], answer["citations"],
                                                  query["gold_pages"])}
            except Exception as error:
                return {"id": key, "error": type(error).__name__,
                        "first_pass_error": "LengthFinishReasonError"}
            finally:
                generator.close()

        destination = output / path.parent.name / "answers.jsonl"
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(generate, key) for key in pending]
            for future in as_completed(futures):
                row = future.result()
                recovered[row["id"]] = row
                print(json.dumps({"candidate": path.parent.name, "id": row["id"],
                                  "error": row.get("error")}), flush=True)
        write_jsonl(destination, sorted(recovered.values(), key=lambda row: row["id"]))
        receipt["configs"][path.parent.name] = {
            "retried_ids": pending, "samples": len(recovered),
            "first_pass_errors": sum(bool(row.get("error")) for row in original),
            "remaining_errors": sum(bool(row.get("error")) for row in recovered.values()),
            "successful_first_pass_answers_unchanged": all(
                row == recovered[row["id"]] for row in original if not row.get("error")
            ),
        }
        write_json(output / "manifest.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    recover(parser.parse_args().name)
