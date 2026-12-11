"""Run the retained control from the immutable source snapshot, using shared data."""

import hashlib
import json
import sys
import time
import zipfile
from pathlib import Path


def main():
    workspace = Path(__file__).resolve().parents[1]
    session = workspace / "runs/longrun-20261021"
    snapshot = session / "baseline-source.zip"
    reference = session / "baseline-runtime"
    reference.mkdir(exist_ok=True)
    with zipfile.ZipFile(snapshot) as archive:
        for name in archive.namelist():
            if name.startswith("src/") and name.endswith(".py"):
                target = (reference / name).resolve()
                assert target.is_relative_to(reference.resolve())
                target.parent.mkdir(parents=True, exist_ok=True)
                data = archive.read(name)
                if target.exists() and target.read_bytes() != data:
                    raise ValueError("Reference source was modified")
                if not target.exists():
                    target.write_bytes(data)
    sys.path.insert(0, str(reference / "src"))
    import ragrag.settings
    ragrag.settings.ROOT = workspace

    from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
    from ragrag.benchmark import ExperimentRuntime
    from ragrag.optimization import BASELINE, summarize

    output = session / "baseline-v4"
    output.mkdir(exist_ok=True)
    config = json.loads((workspace / "configs/round04.json").read_text(encoding="utf-8"))
    config.update(dataset="cfqa-v4", candidates=[BASELINE])
    manifest = json.loads((workspace / "data/prepared/cfqa-v4/manifest.json").read_text(encoding="utf-8"))
    commitment = {"config": config, "source_snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                  "dataset_hash": manifest["corpus_hash"], "split_hashes": manifest["split_hashes"],
                  "imported_module": str(Path(ragrag.settings.__file__).relative_to(workspace)),
                  "boundary": "Retained source from before long-run changes. Train/dev only. No test evaluation."}
    receipt = output / "commitment.json"
    if receipt.exists() and json.loads(receipt.read_text(encoding="utf-8")) != commitment:
        raise ValueError("Baseline commitment changed")
    write_json(receipt, commitment)
    started = time.perf_counter()
    runtime = ExperimentRuntime(config)
    write_json(output / "index-ready.json", {"seconds": time.perf_counter() - started,
                                           "clean_chunks": len(runtime.clean),
                                           "structured_chunks": len(runtime.structured),
                                           "pages": len(runtime.pages)})
    try:
        for split in ("train", "dev"):
            path = output / f"{split}.jsonl"
            queries = read_jsonl(runtime.data_root / f"{split}.jsonl")
            if path.exists():
                rows = read_jsonl(path)
                if {r["id"] for r in rows} != {q["id"] for q in queries}:
                    raise ValueError("Partial baseline receipt; preserve and investigate")
                continue
            runtime.prefetch(queries, rewrite=True)
            rows = runtime.evaluate(BASELINE, queries)
            by_id = {q["id"]: q for q in queries}
            for row in rows:
                row["stock_code"] = by_id[row["id"]]["stock_code"]
            write_jsonl(path, rows)
            summary = summarize(rows)
            write_json(output / f"{split}-summary.json", summary)
            print(json.dumps({"split": split, **{k: v for k, v in summary.items()
                                                if k != "per_company"}}), flush=True)
        write_json(output / "complete.json", {"seconds": time.perf_counter() - started,
                                             "commitment_hash": fingerprint(commitment)})
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
