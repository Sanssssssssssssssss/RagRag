"""Collect unchanged answer artifacts under explicit comparison arm names."""

import argparse
import hashlib
import json

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.settings import ROOT


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Comparison output must be new")
    arms, inventory = {}, None
    for specification in args.arms:
        name, relative = specification.split("=", 1)
        if not name or name in arms or "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError("Use distinct single-directory arm names")
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT / "runs"):
            raise ValueError("Answers must come from an explicit workspace run")
        records = read_jsonl(path)
        identities = {row["id"]: [row["stock_code"], row["question"], row["reference_answer"], row["gold_pages"]]
                      for row in records}
        if not records or len(identities) != len(records):
            raise ValueError("Answer inventories must be nonempty and unique")
        if inventory is not None and identities != inventory:
            raise ValueError("Compared arms belong to different questions or labels")
        inventory = identities
        arms[name] = {"source": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "rows": len(records)}
    output.mkdir(parents=True)
    for name, receipt in arms.items():
        destination = output / name
        destination.mkdir()
        payload = (ROOT / receipt["source"]).read_bytes()
        if hashlib.sha256(payload).hexdigest() != receipt["sha256"]:
            raise ValueError("Source answer file changed during assembly")
        (destination / "answers.jsonl").write_bytes(payload)
    write_json(output / "commitment.json", {
        "arms": arms, "question_inventory_hash": fingerprint(inventory),
        "boundary": "Exact byte copies only; original arm fields, errors, reused-response flags and answers "
                    "remain unchanged. Directory aliases define the comparison, not a new model run.",
    })
    print(json.dumps({"arms": len(arms), "questions": len(inventory)}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="+", required=True, help="comparison-name=run/path/answers.jsonl")
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
