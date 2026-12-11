"""Judge each distinct question/answer/evidence tuple once across paired arms."""

import argparse
import hashlib
import json

from judge_answers import judge_file

from ragrag.artifacts import fingerprint, read_jsonl, write_json, write_jsonl
from ragrag.settings import ROOT


def run(root):
    arms = {name: read_jsonl(root / name / "answers.jsonl") for name in ("baseline", "table_sources")}
    unique, mapping = {}, {}
    for arm, rows in arms.items():
        mapping[arm] = {}
        for row in rows:
            source = {key: row[key] for key in
                      ("question", "reference_answer", "answer", "evidence", "error") if key in row}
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
    judge_file(combined, resume=True, max_tokens=4000)
    judgments = {row["id"]: row for row in read_jsonl(root / "joint-judge" / "answers-judged.jsonl")}
    summary = {}
    for arm, rows in arms.items():
        output = []
        for row in rows:
            key = mapping[arm][row["id"]]
            result = judgments[key]
            answer_hash = hashlib.sha256(
                json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
            output.append({**result, "id": row["id"], "joint_judge_id": key,
                           "joint_answer_sha256": result["answer_sha256"], "answer_sha256": answer_hash})
        write_jsonl(root / arm / "judge-results.jsonl", output)
        summary[arm] = {
            "samples": len(rows), "errors": sum(bool(r.get("judge_error")) for r in output),
            "correct": sum(r.get("correctness", 0) for r in output),
            "faithful": sum(r.get("faithfulness", 0) for r in output),
        }
    by_id = {arm: {r["id"]: r for r in read_jsonl(root / arm / "judge-results.jsonl")} for arm in arms}
    improvements, regressions = [], []
    for identifier, before in by_id["baseline"].items():
        delta = by_id["table_sources"][identifier].get("correctness", 0) - before.get("correctness", 0)
        if delta > 0:
            improvements.append(identifier)
        elif delta < 0:
            regressions.append(identifier)
    write_json(root / "judgment-summary.json", {
        "arms": summary, "distinct_judgments": len(unique), "improvements": improvements,
        "regressions": regressions,
        "boundary": "Same-model supplementary judgment; identical answer/evidence tuples share a judgment. "
                    "Training analysis only, no promotion or human-accuracy claim.",
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    run(ROOT / parser.parse_args().root)
