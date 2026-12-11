"""Apply the recorded train/dev rules before opening the company holdout."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from ragrag.archive import ARCHIVE_CANDIDATE
from ragrag.artifacts import write_json
from ragrag.settings import ROOT, provider_settings


def failure_rate(summary, profile, context=False):
    rows = ([value for key, value in summary.items() if key.startswith(profile + "/")]
            if context else [summary[profile]])
    total = sum(row["responses" if context else "calls"] for row in rows)
    if not total:
        raise ValueError("Empty generation arm")
    return sum(row["errors"] + row["parse_errors"] for row in rows) / total


def eligible(train, dev, train_fail, dev_fail, train_control_fail, dev_control_fail):
    return (
        train["company_macro_supported_resolution_delta"] > 0
        and dev["company_macro_supported_resolution_delta"] > 0
        and all(row["statuses"].get("second", 0) >= row["statuses"].get("first", 0) for row in (train, dev))
        and train_fail <= train_control_fail and dev_fail <= dev_control_fail
    )


def choose_budget(candidates):
    best = max(row["dev_delta"] for row in candidates if row["eligible"])
    return min(row["pages"] for row in candidates if row["eligible"] and best - row["dev_delta"] <= .01)


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Final selection must not overwrite a previous decision")
    runtime = Path(__file__).resolve().parents[1]
    if not runtime.is_relative_to(ROOT / "runs"):
        raise ValueError("Freeze the selector source with run_frozen.py")
    receipts = {}

    def read(relative):
        path = ROOT / relative
        blob = path.read_bytes()
        receipts[str(path.relative_to(ROOT))] = hashlib.sha256(blob).hexdigest()
        return json.loads(blob)

    reviews = {name: read(getattr(args, name)) for name in
               ("context_train", "context_dev", "prompt_train", "prompt_dev")}
    generations = {
        name: read(str(Path(review["answers"]) /
                       ("generation-summary.json" if name.startswith("context") else "summary.json")))
        for name, review in reviews.items()
    }

    def group(name, comparison):
        row = reviews[name]["supported_core_resolution_groups"][comparison]
        expected = 350 if name.endswith("train") else 242
        if row["missing_observation_sensitivity"]["inventory_questions"] != expected:
            raise ValueError("Selection review does not cover the declared split")
        return row

    candidates = [{"pages": 8, "eligible": True, "train_delta": 0., "dev_delta": 0.,
                   "reason": "retained context control"}]
    for pages in (4, 12, 16):
        train = group("context_train", f"k{pages}_vs_k8")
        dev = group("context_dev", f"k{pages}_vs_k8")
        failures = {
            split: failure_rate(generations[f"context_{split}"], f"k{pages}", True)
            for split in ("train", "dev")}
        control_failures = {
            split: failure_rate(generations[f"context_{split}"], "k8", True) for split in ("train", "dev")}
        candidates.append({
            "pages": pages,
            "eligible": eligible(train, dev, failures["train"], failures["dev"],
                                 control_failures["train"], control_failures["dev"]),
            "train_delta": train["company_macro_supported_resolution_delta"],
            "dev_delta": dev["company_macro_supported_resolution_delta"],
            "failure_rates": failures, "control_failure_rates": control_failures,
        })
    train, dev = group("prompt_train", "source-v2_vs_baseline"), group("prompt_dev", "source-v2_vs_baseline")
    failures = {split: failure_rate(generations[f"prompt_{split}"], "source-v2") for split in ("train", "dev")}
    control_failures = {
        split: failure_rate(generations[f"prompt_{split}"], "baseline") for split in ("train", "dev")}
    prompt_eligible = eligible(train, dev, failures["train"], failures["dev"],
                               control_failures["train"], control_failures["dev"])
    selected = {"context_pages": choose_budget(candidates),
                "prompt_profile": "source-v2" if prompt_eligible else "baseline"}
    model = provider_settings()["LLM_MODEL"]
    if model != "deepseek/deepseek-v4.1-flash":
        raise ValueError("Final validation must retain the user-selected model")
    protocol = ROOT / "runs/longrun-20261021/FINAL_HOLDOUT_PROTOCOL.md"
    write_json(output, {
        "created_utc": datetime.now(timezone.utc).isoformat(), "selected": selected, "model": model,
        "context_candidates": candidates,
        "prompt_candidate": {"eligible": prompt_eligible, "failure_rates": failures,
                             "control_failure_rates": control_failures,
                             "train_delta": train["company_macro_supported_resolution_delta"],
                             "dev_delta": dev["company_macro_supported_resolution_delta"]},
        "source_receipts": receipts,
        "protocol_sha256": hashlib.sha256(protocol.read_bytes()).hexdigest(),
        "runtime_receipt": str((runtime / "runtime.json").relative_to(ROOT)),
        "runtime_source_hash": read(str((runtime / "runtime.json").relative_to(ROOT)))["source_hash"],
        "test_file_sha256": hashlib.sha256((ROOT / "data/prepared/cfqa-v4/test.jsonl").read_bytes()).hexdigest(),
        "retrieval": {"candidate": ARCHIVE_CANDIDATE, "edge_policy": "facts",
                      "aliases": "runs/longrun-20261021/archive-aliases-v6/aliases.json"},
        "baseline": {"context_pages": 8, "prompt_profile": "baseline"},
        "candidate_identical_to_reranked_baseline": selected == {"context_pages": 8, "prompt_profile": "baseline"},
        "boundary": "Selected solely from the recorded train/dev rule. Test JSONL is hashed as bytes, "
                    "not parsed by this selector. Context/prompt combinations still require final validation. "
                    "Same-model source judgments are exploratory proxies, not independent factual accuracy.",
    })
    print(json.dumps({"selected": selected, "prompt_eligible": prompt_eligible,
                      "eligible_page_budgets": [row["pages"] for row in candidates if row["eligible"]]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("context-train", "context-dev", "prompt-train", "prompt-dev", "output"):
        parser.add_argument("--" + name, required=True)
    run(parser.parse_args())
