"""Full retained hybrid retrieval with cached embeddings and a table-policy ablation."""

import argparse
import json
import time

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.benchmark import ExperimentRuntime
from ragrag.optimization import BASELINE, paired_company_bootstrap, summarize
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / "configs/round04.json").read_text(encoding="utf-8"))
    config.update(dataset="cfqa-v3", embedding_cache_only=True, candidates=[BASELINE])
    write_json(output / "commitment.json", {
        "config": config, "candidate": BASELINE, "policies": ["legacy", "strict"],
        "boundary": "Existing train/dev companies and complete hybrid pipeline. Embeddings strictly cache-only. "
                    "This is development/regression evidence, not fresh held-out-company generalization.",
    })
    all_results, summaries = {}, {}
    for policy in ("legacy", "strict"):
        started = time.perf_counter()
        runtime = ExperimentRuntime({**config, "table_context_policy": policy})
        build_seconds = time.perf_counter() - started
        try:
            for split in ("train", "dev"):
                queries = read_jsonl(runtime.data_root / f"{split}.jsonl")
                runtime.prefetch(queries, rewrite=True)
                rows = runtime.evaluate(BASELINE, queries)
                codes = {query["id"]: query["stock_code"] for query in queries}
                for row in rows:
                    row["stock_code"] = codes[row["id"]]
                write_jsonl(output / policy / f"{split}.jsonl", rows)
                all_results[(policy, split)] = rows
                summaries[f"{policy}_{split}"] = summarize(rows)
                write_json(output / "summary.json", summaries)
                print(json.dumps({"policy": policy, "split": split, **{
                    key: value for key, value in summaries[f"{policy}_{split}"].items()
                    if key != "per_company"}}), flush=True)
            write_json(output / policy / "runtime.json", {
                "index_or_load_seconds": build_seconds, "embedding_cache_hits": runtime.embeddings.cache_hits,
                "embedding_remote_texts": runtime.embeddings.remote_texts,
                "structure_audit": runtime.structure_audit,
            })
        finally:
            runtime.close()
    write_json(output / "paired-company-bootstrap.json", {
        split: paired_company_bootstrap(all_results[("legacy", split)], all_results[("strict", split)])
        for split in ("train", "dev")})
    old_dev = read_jsonl(ROOT / "runs/round05/previous_default/dev.jsonl")
    old_ranks = {row["id"]: row["retrieved_pages"] for row in old_dev}
    new_ranks = {row["id"]: row["retrieved_pages"] for row in all_results[("legacy", "dev")]}
    write_json(output / "retained-control-verification.json", {
        "previous_dev_hash": fingerprint(old_ranks), "current_dev_hash": fingerprint(new_ranks),
        "exact_retained_rank_parity": old_ranks == new_ranks,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="runs/longrun-20261021/hybrid-cleaning-v1")
    run(parser.parse_args())
