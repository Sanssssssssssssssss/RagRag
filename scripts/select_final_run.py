"""Freeze the final development-set choice before opening the fresh holdout."""

import argparse
import json

from ragrag.artifacts import fingerprint, write_json
from ragrag.benchmark import rank_key
from ragrag.settings import ROOT


def select(names):
    output = ROOT / "runs/deepseek-final-selection.json"
    if output.exists():
        raise ValueError("Preserve the existing final choice")
    candidates = []
    for name in names:
        root = ROOT / "runs" / name
        if (root / "holdout-started.json").exists():
            raise ValueError("Selection must precede every holdout")
        selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
        winner = selection["candidate"]["name"]
        score = next(row for row in selection["dev"] if row["name"] == winner)
        candidates.append({
            "run": name, "candidate": winner, "dev": score,
            "selection_hash": fingerprint(selection),
        })
    chosen = sorted(candidates, key=lambda row: rank_key(row["dev"]))[0]
    receipt = {
        "selected_run": chosen["run"], "candidate": chosen["candidate"],
        "rule": "Compare round03/round04 winners by dev Recall@8, then NDCG@10 and MRR. No holdout results used.",
        "candidates": candidates,
        "boundary": "Development data reused for tuning. Only the final winner is tested on cfqa-v2 test.",
    }
    write_json(output, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    select(parser.parse_args().runs)
