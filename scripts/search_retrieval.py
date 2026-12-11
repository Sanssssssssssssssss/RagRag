"""Bounded random/TPE search, cached rerank grid, and a once-only fresh holdout."""

import argparse
import gzip
import hashlib
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import optuna
from haystack import Document

from ragrag.advanced import fuse_candidates
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.benchmark import ExperimentRuntime
from ragrag.experiment import code_fingerprint
from ragrag.optimization import (
    BASELINE,
    cost_key,
    paired_company_bootstrap,
    pareto_front,
    quality_key,
    replay_pages,
    result_row,
    summarize,
)
from ragrag.reranking import blend_ranks
from ragrag.settings import ROOT, provider_settings
from ragrag.structure import parent_page_map

SEED = 20261020
POOLS = (24, 48, 80)
BLENDS = (.3, .5, .7, .9, 1.)


def source_identity():
    return fingerprint([code_fingerprint(), hashlib.sha256(Path(__file__).read_bytes()).hexdigest()])


def dump_gzip(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)


def load_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def ensure_identity(root):
    commitment = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    if commitment["search_source_hash"] != source_identity():
        raise ValueError("Source changed after protocol freeze")
    manifest = json.loads((ROOT / "data/prepared" / commitment["config"]["dataset"] /
                           "manifest.json").read_text(encoding="utf-8"))
    if commitment["dataset_hash"] != manifest["corpus_hash"]:
        raise ValueError("Dataset changed")
    data_root = ROOT / "data/prepared" / commitment["config"]["dataset"]
    if fingerprint(read_jsonl(data_root / "pages.jsonl")) != commitment["dataset_hash"]:
        raise ValueError("Corpus bytes disagree with manifest")
    for split, expected in commitment["split_hashes"].items():
        if fingerprint(read_jsonl(data_root / f"{split}.jsonl")) != expected:
            raise ValueError(f"Split changed: {split}")
    settings = provider_settings()
    if any(settings[key] != model for key, model in commitment["models"].items()):
        raise ValueError("Model changed")
    return commitment


def begin(root):
    root.mkdir(parents=True, exist_ok=False)
    config = json.loads((ROOT / "configs/round04.json").read_text(encoding="utf-8"))
    config.update(dataset="cfqa-v3", candidates=[BASELINE])
    manifest = json.loads((ROOT / "data/prepared/cfqa-v3/manifest.json").read_text(encoding="utf-8"))
    settings = provider_settings()
    commitment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "code_hash": code_fingerprint(), "search_source_hash": source_identity(),
        "dataset_hash": manifest["corpus_hash"], "split_hashes": manifest["split_hashes"],
        "models": {key: settings[key] for key in ("LLM_MODEL", "EMBEDDING_MODEL", "RERANK_MODEL")},
        "ledger_start": len(read_jsonl(ROOT / "runs/api-usage.jsonl")),
        "seed": SEED, "samplers": {"random": 128, "tpe": 128}, "optuna_version": optuna.__version__,
        "stage1": "Optimize company-macro Recall@8; NDCG@10*1e-4 breaks ties. No reranking.",
        "stage2": "Best topology from each rewrite family plus previous default; pool 24/48/80 x blend .3/.5/.7/.9/1. All 86 training questions, no pruning.",
        "dev_rule": "Best training configuration per rewrite family plus previous default; rank by company-macro Recall@8, NDCG@10, MRR.",
        "deployment_rule": "Among dev candidates within .01 macro Recall@8 and .015 macro NDCG@10 of the quality winner, minimize query-planner call count, then rerank pages, then branch depth.",
        "stop_rule": "256 proposal trials + at most 45 rerank configurations; at most 3 dev candidates; freeze before fresh test once. No tuning on test.",
        "boundary": "Development splits reused; fresh test companies excluded from v1/v2. Stage1 is a proposal heuristic, not an exhaustive search of end-to-end reranked pipelines. Cost counts are not measured latency.",
    }
    write_json(root / "commitment.json", commitment)
    with zipfile.ZipFile(root / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in (ROOT / "src").rglob("*.py"):
            archive.write(path, path.relative_to(ROOT))
        archive.write(__file__, "scripts/search_retrieval.py")


def collect(runtime, queries, path):
    if path.exists():
        bank = load_gzip(path)
        if [row["query"]["id"] for row in bank] != [q["id"] for q in queries]:
            raise ValueError("Feature bank query mismatch")
        return bank
    runtime.prefetch(queries, rewrite=True)
    system = runtime.system(BASELINE)
    bank = []
    try:
        for number, query in enumerate(queries, 1):
            branches = system.recall_branches(query["question"])
            bank.append({"query": query, "branches": [
                [[doc.to_dict() for doc in branch] for branch in variant] for variant in branches]})
            if number % 20 == 0:
                print(json.dumps({"collected": number, "total": len(queries)}), flush=True)
    finally:
        system.close()
    dump_gzip(path, bank)
    return bank


def suggest(trial):
    weights = [trial.suggest_float(f"weight_{key}", .05, .85) for key in ("dense", "table", "page")]
    return {**BASELINE, "name": f"trial_{trial.number}", "rerank": False, "blend": 1.,
            "rewrite": trial.suggest_categorical("rewrite", [False, True]),
            "branch_depth": trial.suggest_categorical("branch_depth", [40, 80]),
            "branch_weights": [x / sum(weights) for x in weights],
            "rrf_k": trial.suggest_categorical("rrf_k", [5, 15, 30, 60, 90]),
            "query_rrf_k": trial.suggest_categorical("query_rrf_k", [10, 30, 60]),
            "original_weight": trial.suggest_categorical("original_weight", [1., 2., 4.])}


def proposals(root, bank):
    output = root / "proposals.json"
    if output.exists():
        return json.loads(output.read_text(encoding="utf-8"))
    features = [
        (row["query"], [[[Document.from_dict(doc).meta["page_id"] for doc in branch]
                         for branch in variant] for variant in row["branches"]])
        for row in bank
    ]
    records = []
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for name, sampler in (("random", optuna.samplers.RandomSampler(seed=SEED)),
                          ("tpe", optuna.samplers.TPESampler(seed=SEED, n_startup_trials=24))):
        started = time.perf_counter()
        study = optuna.create_study(direction="maximize", sampler=sampler)

        def objective(trial):
            candidate = suggest(trial)
            candidate["name"] = f"{name}_{trial.number:03}"
            rows = [result_row(q, replay_pages(branches, candidate)) for q, branches in features]
            metrics = summarize(rows)
            records.append({"sampler": name, "trial": trial.number, "candidate": candidate,
                            "metrics": metrics, "elapsed_s": time.perf_counter() - started})
            if (trial.number + 1) % 32 == 0:
                best = sorted([r for r in records if r["sampler"] == name],
                              key=lambda r: quality_key(r["metrics"]))[0]
                print(json.dumps({"sampler": name, "trials": trial.number + 1,
                                  "best_macro_recall8": best["metrics"]["macro_recall@8"]}), flush=True)
            return metrics["macro_recall@8"] + 1e-4 * metrics["macro_ndcg@10"]

        study.optimize(objective, n_trials=128)
    write_json(output, records)
    return records


def training_grid(root, runtime, bank, proposals):
    output = root / "training-grid.json"
    if output.exists():
        return json.loads(output.read_text(encoding="utf-8"))
    topologies = [BASELINE]
    for rewrite in (False, True):
        best = sorted([r for r in proposals if r["candidate"]["rewrite"] == rewrite],
                      key=lambda r: quality_key(r["metrics"]))[0]["candidate"]
        topologies.append(best)
    parents = parent_page_map(runtime.annotated)
    decoded = [(row["query"], [[[Document.from_dict(doc) for doc in branch]
                               for branch in variant] for variant in row["branches"]]) for row in bank]
    summaries = []
    for topology in topologies:
        score_path = root / "scores" / f"{topology['name']}.json.gz"
        if score_path.exists():
            scored = load_gzip(score_path)
        else:
            def score(pair):
                query, branches = pair
                pools = {}
                for pool in POOLS:
                    docs = fuse_candidates(branches, parents, {**topology, "pool_size": pool})
                    scores = runtime.reranker.scores(query["question"], docs)
                    pools[str(pool)] = {"pages": [doc.id for doc in docs], "scores": scores}
                return {"query": query, "pools": pools}
            with ThreadPoolExecutor(max_workers=runtime.config["rerank_workers"]) as executor:
                scored = []
                for row in executor.map(score, decoded):
                    scored.append(row)
                    if len(scored) % 20 == 0:
                        print(json.dumps({"rerank_topology": topology["name"], "scored": len(scored)}), flush=True)
            dump_gzip(score_path, scored)
        for pool in POOLS:
            for blend in BLENDS:
                candidate = {**topology, "name": f"{topology['name']}_p{pool}_b{round(blend * 100)}",
                             "pool_size": pool, "blend": blend, "rerank": blend < 1}
                rows = []
                for item in scored:
                    entry = item["pools"][str(pool)]
                    docs = [Document(id=page, content="", meta={"page_id": page}) for page in entry["pages"]]
                    order = blend_ranks(docs, entry["scores"], blend)
                    rows.append(result_row(item["query"], [doc.id for doc in order]))
                summaries.append({"candidate": candidate, "metrics": summarize(rows)})
                write_jsonl(root / "training" / f"{candidate['name']}.jsonl", rows)
        print(json.dumps({"completed_topology": topology["name"]}), flush=True)
    write_json(output, summaries)
    write_json(root / "train-pareto.json", pareto_front(summaries))
    return summaries


def tune(root):
    if not root.exists():
        begin(root)
    commitment = ensure_identity(root)
    if (root / "selection.json").exists():
        raise ValueError("Selection already frozen")
    runtime = ExperimentRuntime(commitment["config"])
    try:
        train = read_jsonl(runtime.data_root / "train.jsonl")
        bank = collect(runtime, train, root / "train-bank.json.gz")
        proposal_rows = proposals(root, bank)
        grid = training_grid(root, runtime, bank, proposal_rows)
        finalists = [BASELINE]
        for rewrite in (False, True):
            finalists.append(sorted([r for r in grid if r["candidate"]["rewrite"] == rewrite],
                                     key=lambda r: quality_key(r["metrics"]))[0]["candidate"])
        write_json(root / "finalists.json", finalists)
        dev = read_jsonl(runtime.data_root / "dev.jsonl")
        runtime.prefetch(dev, rewrite=True)
        summaries = []
        by_id = {q["id"]: q for q in dev}
        for candidate in finalists:
            rows = runtime.evaluate(candidate, dev)
            for row in rows:
                row["stock_code"] = by_id[row["id"]]["stock_code"]
            write_jsonl(root / candidate["name"] / "dev.jsonl", rows)
            summaries.append({"candidate": candidate, "metrics": summarize(rows)})
        write_json(root / "dev-summary.json", summaries)
        quality = sorted(summaries, key=lambda row: quality_key(row["metrics"]))[0]
        eligible = [r for r in summaries
                    if r["metrics"]["macro_recall@8"] >= quality["metrics"]["macro_recall@8"] - .01
                    and r["metrics"]["macro_ndcg@10"] >= quality["metrics"]["macro_ndcg@10"] - .015]
        chosen = sorted(eligible, key=lambda row: (cost_key(row["candidate"]), quality_key(row["metrics"])))[0]
        selection = {"candidate": chosen["candidate"], "quality_candidate": quality["candidate"],
                     "finalists": finalists, "dev": summaries, "commitment_hash": fingerprint(commitment),
                     "frozen_utc": datetime.now(timezone.utc).isoformat()}
        write_json(root / "selection.json", selection)
        write_json(root / "dev-pareto.json", pareto_front(summaries))
        print(json.dumps(selection, ensure_ascii=False), flush=True)
    finally:
        runtime.close()


def holdout(root):
    commitment = ensure_identity(root)
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    if fingerprint(commitment) != selection["commitment_hash"]:
        raise ValueError("Selection does not match commitment")
    sentinel = root / "holdout-started.json"
    if sentinel.exists():
        raise ValueError("Holdout already started; preserve it")
    write_json(sentinel, {"selection_hash": fingerprint(selection), "time": time.time()})
    runtime = ExperimentRuntime(commitment["config"])
    try:
        queries = read_jsonl(runtime.data_root / "test.jsonl")
        runtime.prefetch(queries, rewrite=True)
        by_id = {q["id"]: q for q in queries}
        results, summaries = {}, []
        for candidate in selection["finalists"]:
            rows = runtime.evaluate(candidate, queries)
            for row in rows:
                row["stock_code"] = by_id[row["id"]]["stock_code"]
            results[candidate["name"]] = rows
            write_jsonl(root / candidate["name"] / "test.jsonl", rows)
            summaries.append({"candidate": candidate, "metrics": summarize(rows)})
            print(json.dumps({"test": candidate["name"], **summaries[-1]["metrics"]}), flush=True)
        write_json(root / "holdout-summary.json", summaries)
        write_json(root / "paired-bootstrap.json", {
            name: paired_company_bootstrap(results[BASELINE["name"]], rows)
            for name, rows in results.items() if name != BASELINE["name"]})
    finally:
        runtime.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["tune", "holdout"])
    parser.add_argument("--name", default="round05")
    args = parser.parse_args()
    {"tune": tune, "holdout": holdout}[args.phase](ROOT / "runs" / args.name)
