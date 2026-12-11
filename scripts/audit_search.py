"""Check frozen artifacts, company isolation, metrics, and actual retrieval replay."""

import argparse
import gzip
import hashlib
import json
from collections import Counter

from haystack import Document
from search_retrieval import ensure_identity

from ragrag.advanced import fuse_candidates
from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.benchmark import ExperimentRuntime
from ragrag.metrics import retrieval_metrics
from ragrag.optimization import replay_pages, summarize
from ragrag.settings import ROOT
from ragrag.structure import annotate_pages, page_document


def audit(root):
    commitment = ensure_identity(root)
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    data = ROOT / "data/prepared" / commitment["config"]["dataset"]
    splits = {name: read_jsonl(data / f"{name}.jsonl") for name in ("train", "dev", "test")}
    companies = {name: {row["stock_code"] for row in rows} for name, rows in splits.items()}
    old_companies = set()
    for name in ("cfqa-v1", "cfqa-v2"):
        manifest = json.loads((ROOT / f"data/prepared/{name}/manifest.json").read_text(encoding="utf-8"))
        old_companies.update(report["stock_code"] for report in manifest["reports"])
    checks = {
        "source_data_model_identity": True,
        "selection_bound_to_protocol": selection["commitment_hash"] == fingerprint(commitment),
        "test_never_exposed_company": not bool(companies["test"] & old_companies),
        "company_disjoint": not any(companies[a] & companies[b] for a, b in
                                    (("train", "dev"), ("train", "test"), ("dev", "test"))),
    }
    for split, summary_name in (("dev", "dev-summary.json"), ("test", "holdout-summary.json")):
        summaries = json.loads((root / summary_name).read_text(encoding="utf-8"))
        queries = {row["id"]: row for row in splits[split]}
        for summary in summaries:
            name = summary["candidate"]["name"]
            rows = read_jsonl(root / name / f"{split}.jsonl")
            checks[f"{split}/{name}/complete"] = len(rows) == len(queries) and {
                row["id"] for row in rows} == queries.keys()
            checks[f"{split}/{name}/metrics"] = all(
                row["metrics"] == retrieval_metrics(row["retrieved_pages"], queries[row["id"]]["gold_pages"])
                for row in rows)
            checks[f"{split}/{name}/summary"] = summarize(rows) == summary["metrics"]
    # Exercise real retrievers, not just two rank-fusion implementations.
    with gzip.open(root / "train-bank.json.gz", "rt", encoding="utf-8") as stream:
        bank = json.load(stream)[:8]
    runtime = ExperimentRuntime(commitment["config"])
    parity = []
    try:
        for candidate in selection["finalists"]:
            system = runtime.system(candidate)
            try:
                for item in bank:
                    branches = [[[Document.from_dict(doc) for doc in branch]
                                 for branch in variant] for variant in item["branches"]]
                    rank_features = [[[doc.meta["page_id"] for doc in branch] for branch in variant]
                                     for variant in branches]
                    replay = replay_pages(rank_features, candidate)
                    common = [doc.id for doc in fuse_candidates(branches, system.parents, candidate)]
                    online = [doc.id for doc in system.candidate_search(item["query"]["question"])]
                    parity.append({"candidate": candidate["name"], "id": item["query"]["id"],
                                   "fusion_exact": common == replay, "online_exact": online == replay,
                                   "online_top8_exact": online[:8] == replay[:8]})
            finally:
                system.close()
    finally:
        runtime.close()
    checks["rank_fusion_parity"] = all(row["fusion_exact"] for row in parity)
    checks["retriever_replay_parity"] = all(row["online_exact"] for row in parity)
    write_json(root / "verification.json", {"checks": checks, "parity": parity,
                                          "passed": all(checks.values())})
    print(json.dumps({"checks": len(checks), "failed": [k for k, v in checks.items() if not v],
                      "parity_mismatches": [r for r in parity if not r["online_exact"]]}), flush=True)
    if not all(checks.values()):
        raise SystemExit(1)


def audit_answers(root):
    commitment = ensure_identity(root)
    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    queries = {r["id"]: r for r in read_jsonl(
        ROOT / "data/prepared" / commitment["config"]["dataset"] / "test.jsonl")}
    checks = {}
    for candidate in selection["finalists"]:
        name = candidate["name"]
        rows = read_jsonl(root / name / "answers.jsonl")
        judgments = read_jsonl(root / name / "answers-judged.jsonl")
        answer_map = {r["id"]: r for r in rows}
        retrieval = {r["id"]: r for r in read_jsonl(root / name / "test.jsonl")}
        valid = [r for r in rows if not r.get("error")]
        checks[f"{name}/complete"] = len(rows) == len(queries) and answer_map.keys() == queries.keys()
        checks[f"{name}/judgments_complete"] = (
            len(judgments) == len(queries) and {r["id"] for r in judgments} == queries.keys())
        checks[f"{name}/model"] = all(r["model"] == commitment["models"]["LLM_MODEL"] for r in valid)
        checks[f"{name}/references"] = all(
            r["reference_answer"] == queries[r["id"]]["answer"] for r in valid)
        checks[f"{name}/evidence"] = all(
            r["evidence"] == [{"page_id": doc.meta["page_id"], "text": doc.content[:10000]}
                              for doc in [Document.from_dict(d) for d in
                                          retrieval[r["id"]]["documents"][:8]]]
            for r in valid)
        checks[f"{name}/judge_bound_to_answer"] = all(
            r["answer_sha256"] == hashlib.sha256(json.dumps(
                answer_map[r["id"]], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            for r in judgments)
    write_json(root / "answer-verification.json", {"checks": checks, "passed": all(checks.values())})
    print(json.dumps({"answer_checks": len(checks), "failed": [k for k, v in checks.items() if not v]}))
    if not all(checks.values()):
        raise SystemExit(1)


def audit_context(root):
    commitment = ensure_identity(root)
    data = ROOT / "data/prepared" / commitment["config"]["dataset"]
    train = read_jsonl(data / "train.jsonl")
    reports = {page.split(":")[0] for query in train for page in query["gold_pages"]}
    pages = [page for page in read_jsonl(data / "pages.jsonl") if page["report_id"] in reports]
    counts, examples = Counter(), []
    for page in annotate_pages(pages):
        parent = page_document(page).content
        tables = [row for row in page["rows"] if row["type"] == "excel"]
        headers = sorted({row["table_header"] for row in tables
                          if row["table_header"] and row["table_header"] not in parent})
        units = sorted({row["unit"] for row in tables if row["unit"] and row["unit"] not in parent})
        counts["train_document_pages"] += 1
        counts["table_pages"] += bool(tables)
        counts["parent_over_10000_characters"] += len(parent) > 10000
        counts["inherited_header_not_in_parent"] += bool(headers)
        counts["inherited_unit_not_in_parent"] += bool(units)
        if (headers or units) and len(examples) < 6:
            examples.append({"page_id": page["page_id"],
                             "inherited_headers_absent_from_parent": headers[:2],
                             "inherited_units_absent_from_parent": units[:2]})
    write_json(root / "training-context-audit.json", {
        "counts": dict(counts), "examples": examples,
        "boundary": "Training documents only. Deterministic structural flags, not a human audit or measured answer errors. Some inherited metadata may itself be stale; validate boundaries before insertion.",
    })
    print(json.dumps(dict(counts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="round05")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--answers-only", action="store_true")
    mode.add_argument("--context-only", action="store_true")
    args = parser.parse_args()
    action = audit_answers if args.answers_only else audit_context if args.context_only else audit
    action(ROOT / "runs" / args.name)
