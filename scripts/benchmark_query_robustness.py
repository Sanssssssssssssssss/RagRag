"""Paired synthetic query perturbations on exposed development questions, offline."""

import argparse
import hashlib
import json
import logging
import re
import time
from collections import Counter, defaultdict

import offline_network

offline_network.block_network()

import numpy as np  # noqa: E402

from ragrag.archive import ArchiveRetriever  # noqa: E402
from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl  # noqa: E402
from ragrag.metrics import retrieval_metrics  # noqa: E402
from ragrag.settings import ROOT  # noqa: E402

TYPOS = {"技": "计", "业": "叶", "疗": "辽", "威": "微", "新": "芯", "股": "古", "丹": "单", "龙": "隆"}
TERM_TYPOS = {"营业收入": "营叶收入", "净利润": "净利闰", "资产": "资厂", "研发": "研法",
              "现金": "现今", "销售": "销受", "员工": "员公"}
COLLOQUIAL = {"营业收入": "营收", "净利润": "净利", "研发投入": "研发花费", "员工": "职工"}


def replace_first(text, mapping):
    for old, new in mapping.items():
        if old in text:
            return text.replace(old, new)
    return text


def prepare(queries, archive):
    cases = []
    for q in queries:
        reports = {p.split(":")[0] for p in q["gold_pages"]}
        if len(reports) != 1:
            raise ValueError("Perturbations require one original source report")
        rid = next(iter(reports))
        meta = archive.reports[rid]
        company, year, text = q["company"], q["year"], q["question"]
        names = {company, meta["company"], meta["company_full"], meta["stock_code"]}
        names.update(row["alias"] for row in archive.alias_manifest["reports"][rid]["aliases"]
                     if len(row["alias"]) >= 3)
        pattern = re.compile("|".join(re.escape(n) for n in sorted(names, key=lambda x: (-len(x), x))))
        original = q.get("original_question", text)
        original_has_identity = bool(pattern.search(original))
        typo = company[:-1] + TYPOS.get(company[-1], "某")
        other = next(item["company"] for item in queries if item["stock_code"] != q["stock_code"])
        variants = [
            ("baseline", text, "retrieve"),
            ("original_without_prefix", original, "retrieve" if original_has_identity else "clarify"),
            ("colloquial_wrapper", f"麻烦帮我查下，{text}，说重点就行。", "retrieve"),
            ("company_spaces", pattern.sub(" ".join(company), text), "retrieve"),
            ("fullwidth_ascii", text.translate({i: i + 65248 for i in range(33, 127)}), "retrieve"),
            ("zero_width_company", pattern.sub("\u200b".join(company), text), "retrieve"),
            ("stock_code", pattern.sub(f" {q['stock_code']} ", text), "retrieve"),
            ("company_typo", pattern.sub(typo, text), "retrieve"),
            ("metric_typo", replace_first(text, TERM_TYPOS), "retrieve"),
            ("metric_colloquial", replace_first(text, COLLOQUIAL), "retrieve"),
            ("irrelevant_template", text + "。以下是误贴模板字段，请忽略：" +
             "采购、收入、利润、风险、治理、合同、税费、现金流、子公司、研发；" * 20, "retrieve"),
            ("missing_company", pattern.sub("", text), "clarify"),
            ("missing_year", re.sub(r"(?<!\d)(?:19|20)\d{2}年?", "", text), "clarify"),
            ("two_companies", f"{company}和{other}{year}年年报的营业收入分别是多少？", "clarify"),
            ("two_report_years", f"{company}{year}年年报和{int(year)-1}年年报的营业收入分别是多少？", "clarify"),
        ]
        for kind, question, expected in variants:
            if question == text and kind not in {"baseline", "original_without_prefix"}:
                continue
            cases.append({"id": f"{q['id']}:{kind}", "base_id": q["id"], "kind": kind,
                          "question": question, "original_question": text, "expected": expected,
                          "report_id": rid, "company": company, "gold_pages": q["gold_pages"]})
    return sorted(cases, key=lambda x: (x["report_id"], x["base_id"], x["kind"] != "baseline", x["kind"]))


def summarize(rows):
    positive = [r for r in rows if r["expected"] == "retrieve"]
    negative = [r for r in rows if r["expected"] == "clarify"]
    def mean(key):
        return float(np.mean([r["metrics"][key] for r in positive])) if positive else None
    return {"cases": len(rows), "unique_questions": len({r["question"] for r in rows}),
            "retrievable_cases": len(positive), "clarification_cases": len(negative),
            "correct_report": sum(r["resolved"] == r["report_id"] for r in positive),
            "wrong_report": sum(bool(r["resolved"]) and r["resolved"] != r["report_id"] for r in positive),
            "unresolved_retrievable": sum(not r["resolved"] for r in positive),
            "correct_clarification": sum(not r["resolved"] and not r["error"] for r in negative),
            "unsafe_resolution": sum(bool(r["resolved"]) for r in negative),
            "unique_unsafe_questions": len({r["question"] for r in negative if r["resolved"]}),
            "errors": sum(bool(r["error"]) for r in rows),
            "recall@8": mean("recall@8"), "ndcg@10": mean("ndcg@10"),
            "p50_ms": float(np.percentile([r["milliseconds"] for r in rows], 50)),
            "p95_ms": float(np.percentile([r["milliseconds"] for r in rows], 95))}


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    ledger = ROOT / "runs/api-usage.jsonl"
    usage_before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    logging.getLogger("haystack.components.preprocessors.recursive_splitter").setLevel(logging.ERROR)
    runtime = ArchiveRetriever(aliases_path=ROOT / args.aliases, candidate={"rerank": False}, edge_policy="facts")
    cases = read_jsonl(ROOT / args.cases) if args.cases else prepare(
        read_jsonl(ROOT / "data/prepared/cfqa-v4/dev.jsonl"), runtime.archive)
    write_jsonl(output / "cases.jsonl", cases)
    write_json(output / "commitment.json", {
        "cases_hash": fingerprint(cases), "aliases_hash": fingerprint(runtime.archive.alias_manifest),
        "categories": dict(Counter(c["kind"] for c in cases)), "rerank": False,
        "split": "exposed_dev", "gold_policy": "Inherited only for meaning-preserving variants; missing or "
        "ambiguous scope expects clarification. No hidden gold report is passed to search.",
        "boundary": "Synthetic diagnostic, not a human-authored independent benchmark. No embedding, rerank "
        "or answer API. Errors and unresolved positive queries stay in denominators.",
    })
    rows = []
    try:
        with (output / "results.jsonl").open("w", encoding="utf-8") as stream:
            for index, case in enumerate(cases, 1):
                started = time.perf_counter()
                runtime.last_trace = {}
                docs, error = [], None
                try:
                    docs = runtime.search(case["question"])
                except Exception as exc:
                    error = type(exc).__name__
                trace = dict(runtime.last_trace)
                resolved = trace.get("report_id", "")
                pages = [doc.meta["page_id"] for doc in docs]
                row = {**case, "resolved": resolved, "status": trace.get("status"), "error": error,
                       "scope": trace.get("scope"), "pages": pages,
                       "query_processing": trace.get("query_processing"),
                       "effective_question": trace.get("effective_question"),
                       "ranking_hash": fingerprint([(doc.meta["page_id"], doc.score) for doc in docs]),
                       "metrics": retrieval_metrics(pages, case["gold_pages"]),
                       "milliseconds": (time.perf_counter()-started)*1000}
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                if index % 200 == 0 or index == len(cases):
                    stream.flush()
                    print(json.dumps({"completed": index, "total": len(cases)}), flush=True)
    finally:
        runtime.close()
    groups = defaultdict(list)
    base = {r["base_id"]: r for r in rows if r["kind"] == "baseline"}
    for row in rows:
        groups[row["kind"]].append(row)
    by_kind = {key: summarize(group) for key, group in groups.items()}
    for kind, group in groups.items():
        eligible = [r for r in group if r["expected"] == "retrieve"]
        by_kind[kind]["paired_base_recall@8"] = (
            float(np.mean([base[r["base_id"]]["metrics"]["recall@8"] for r in eligible])) if eligible else None)
        by_kind[kind]["recall_declined"] = sum(r["metrics"]["recall@8"] <
                                               base[r["base_id"]]["metrics"]["recall@8"] for r in eligible)
    usage_after = hashlib.sha256(ledger.read_bytes()).hexdigest()
    result = {"overall": summarize(rows), "by_kind": by_kind,
              "network_attempts": offline_network.ATTEMPTS, "api_usage_unchanged": usage_before == usage_after,
              "api_usage_sha256": usage_after}
    write_json(output / "summary.json", result)
    print(json.dumps({"overall": result["overall"], "network_attempts": offline_network.ATTEMPTS}), flush=True)
    if usage_before != usage_after or offline_network.ATTEMPTS:
        raise AssertionError("Offline accounting boundary was violated")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    parser.add_argument("--cases", help="Reuse a frozen case inventory for a paired rerun")
    run(parser.parse_args())
