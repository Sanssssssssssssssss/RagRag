"""Deduplicated supplementary judgments across the natural-question experiment."""

import argparse
import json

import numpy as np
from judge_answers import judge_file

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.settings import ROOT


def run(root, max_tokens=8192):
    commitment = json.loads((root / "commitment.json").read_text(encoding="utf-8"))
    arms = {arm: read_jsonl(root / arm / "answers.jsonl") for arm in commitment["arms"]}
    unique, mapping = {}, {}
    for arm, rows in arms.items():
        if len(rows) != commitment["queries"] or len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Answers are incomplete or duplicated")
        mapping[arm] = {}
        for row in rows:
            source = {key: row[key] for key in
                      ("question", "reference_answer", "answer", "evidence", "error") if key in row}
            if not row.get("error") and "evidence" not in source:
                if row.get("context_page_ids"):
                    raise ValueError("A nonempty answer context has no captured evidence")
                source["evidence"] = []
            key = fingerprint(source)
            unique.setdefault(key, {"id": key, **source})
            mapping[arm][row["id"]] = key
    combined = root / "joint-judge" / "answers.jsonl"
    if combined.exists():
        if read_jsonl(combined) != list(unique.values()):
            raise ValueError("Previously judged source changed")
    else:
        write_jsonl(combined, unique.values())
    write_json(root / "joint-judge" / "mapping.json", mapping)
    judge_file(combined, resume=True, max_tokens=max_tokens)
    judgments = {row["id"]: row for row in read_jsonl(root / "joint-judge" / "answers-judged.jsonl")}
    enriched, summary = {}, {}
    for arm, rows in arms.items():
        enriched[arm] = []
        for row in rows:
            result = judgments[mapping[arm][row["id"]]]
            enriched[arm].append({
                **result, "id": row["id"], "stock_code": row["stock_code"], "question": row["question"],
                "answer_sha256": fingerprint(row), "joint_judge_id": mapping[arm][row["id"]],
            })
        write_jsonl(root / arm / "judge-results.jsonl", enriched[arm])
        summary[arm] = {
            "samples": len(rows), "errors": sum(bool(row.get("judge_error")) for row in enriched[arm]),
            **{metric: sum(row.get(metric, 0) for row in enriched[arm])
               for metric in ("correctness", "faithfulness")},
        }
    baseline = {row["id"]: row for row in enriched["control"]}
    companies = sorted({row["stock_code"] for row in baseline.values()})
    rng = np.random.default_rng(20261021)
    samples = rng.integers(len(companies), size=(5000, len(companies)))
    comparisons = {}
    for arm, rows in enriched.items():
        if arm == "control":
            continue
        delta_by_id = {row["id"]: row.get("correctness", 0) - baseline[row["id"]].get("correctness", 0)
                       for row in rows}
        company_deltas = np.array([
            np.mean([delta_by_id[identifier] for identifier, row in baseline.items()
                     if row["stock_code"] == company]) for company in companies
        ])
        comparisons[arm] = {
            "improvements": [key for key, delta in delta_by_id.items() if delta > 0],
            "regressions": [key for key, delta in delta_by_id.items() if delta < 0],
            "company_macro_delta": float(company_deltas.mean()),
            "company_bootstrap_ci95": np.percentile(company_deltas[samples].mean(axis=1), [2.5, 97.5]).tolist(),
        }
    write_json(root / "judgment-summary.json", {
        "arms": summary, "comparisons_to_control": comparisons, "distinct_judgments": len(unique),
        "judge_max_tokens": max_tokens,
        "boundary": "Same-model supplementary judgments with imperfect reference labels; not human accuracy. "
                    "Identical answer/evidence tuples share judgments. Oracle results use known relevant pages.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--max-tokens", type=int, default=8192)
    args = parser.parse_args()
    run(ROOT / args.root, args.max_tokens)
