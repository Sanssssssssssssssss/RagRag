"""Independently recheck numeric receipts, source selection, and continuation coverage."""

import argparse
import hashlib
import inspect
import json
from collections import defaultdict
from decimal import Decimal

import numpy as np

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.numeric_evidence import EvidenceCalculationError, calculate_from_evidence, required_table_pages
from ragrag.settings import ROOT
from ragrag.table_context import annotate_table_context


def run(root, label):
    if not label or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for char in label):
        raise ValueError("Use a simple validation label")
    output = root / label
    output.mkdir(parents=True, exist_ok=False)
    cases = {case["id"]: case for case in read_jsonl(root / "cases.jsonl")}
    codes = {case["stock_code"] for case in cases.values()}
    raw = {page["page_id"]: page for page in read_jsonl(ROOT / "data/prepared/cfqa-v4/pages.jsonl")
           if page["stock_code"] in codes}
    annotated = {page["page_id"]: page for page in annotate_table_context(list(raw.values()))[0]}
    summaries, comparisons = {}, {}
    for arm in ("direct_local", "direct_sources", "verified_sources"):
        source = read_jsonl(root / f"{arm}.jsonl")
        if len(source) != len(cases) or {row["id"] for row in source} != cases.keys():
            raise ValueError("Numeric experiment is incomplete")
        checked = []
        for receipt in source:
            case = cases[receipt["id"]]
            row = next(r for r in annotated[case["page_id"]]["rows"] if r["source_row"] == case["row"])
            required = required_table_pages(case["page_id"], row, raw)
            provided = set(receipt["source_page_ids"])
            answer = receipt.get("answer", {})
            exact_selection = None
            calculator_error = None
            if arm == "verified_sources" and not receipt.get("error"):
                plan = receipt["model_output"]
                references = plan.get("cells", [])
                expected = [(r["page_id"], r["row"], r["column"]) for r in case["expected_cells"]]
                selected = [(r.get("page_id"), r.get("row"), r.get("column")) for r in references]
                exact_selection = selected == expected
                try:
                    answer = calculate_from_evidence(plan, raw, annotated, provided)
                except (EvidenceCalculationError, KeyError, TypeError) as error:
                    calculator_error = str(error)
                    answer = {"abstain": True}
            numeric_correct = False
            try:
                numeric_correct = (not answer.get("abstain")
                                   and Decimal(str(answer.get("value"))) == Decimal(case["expected_value"])
                                   and answer.get("unit") == case["expected_unit"])
            except Exception:
                pass
            citations = answer.get("citations", [])
            cited = (isinstance(citations, list) and set(citations) <= provided
                     and case["page_id"] in citations)
            accepted = bool(numeric_correct and cited and required <= provided
                            and (exact_selection is not False))
            checked.append({
                "id": receipt["id"], "stock_code": case["stock_code"], "operation": case["operation"],
                "receipt_hash": fingerprint(receipt), "numeric_correct": bool(numeric_correct),
                "required_continuation_pages": sorted(required), "missing_pages": sorted(required - provided),
                "exact_selection": exact_selection, "calculator_error": calculator_error,
                "verified_correct": accepted, "abstain": bool(answer.get("abstain")),
            })
        company = defaultdict(list)
        for row in checked:
            company[row["stock_code"]].append(row)
        summaries[arm] = {
            "cases": len(checked), "verified_correct": sum(row["verified_correct"] for row in checked),
            "numeric_correct": sum(row["numeric_correct"] for row in checked),
            "missing_continuity_cases": sum(bool(row["missing_pages"]) for row in checked),
            "wrong_cell_selections": sum(row["exact_selection"] is False for row in checked),
            "company_macro_verified_accuracy": float(np.mean([
                np.mean([row["verified_correct"] for row in rows]) for rows in company.values()])),
            "seconds_p50": float(np.median([row["elapsed_seconds"] for row in source])),
            "seconds_p95": float(np.percentile([row["elapsed_seconds"] for row in source], 95)),
        }
        write_jsonl(output / f"{arm}-validated.jsonl", checked)
        comparisons[arm] = {row["id"]: row for row in checked}
    rng = np.random.default_rng(20261021)
    company_codes = sorted(codes)
    draws = rng.integers(0, len(company_codes), size=(5000, len(company_codes)))
    bootstrap = {}
    for first, second in (("direct_local", "direct_sources"), ("direct_sources", "verified_sources")):
        deltas = np.array([
            np.mean([int(comparisons[second][key]["verified_correct"])
                     - int(comparisons[first][key]["verified_correct"])
                     for key, case in cases.items() if case["stock_code"] == code])
            for code in company_codes])
        bootstrap[f"{second}_minus_{first}"] = {
            "macro_delta": float(deltas.mean()), "ci95": np.percentile(deltas[draws].mean(axis=1), [2.5, 97.5]).tolist()}
    with open(inspect.getsourcefile(calculate_from_evidence), "rb") as stream:
        calculator_hash = hashlib.sha256(stream.read()).hexdigest()
    write_json(output / "validated-summary.json", {
        "arms": summaries, "paired_company_bootstrap": bootstrap,
        "calculator_source_hash": calculator_hash,
        "case_hash": fingerprint(list(cases.values())),
        "boundary": "Offline stricter recheck. Original run receipts remain intact. Source continuity and exact "
                    "selected cells are required in addition to numeric agreement. No regeneration.",
    })
    print(json.dumps(summaries), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--label", default="validation-v3")
    args = parser.parse_args()
    run(ROOT / args.root, args.label)
