"""Exercise real retrieval, reranking and generation on training questions."""

import json

from ragrag.artifacts import read_jsonl, write_json
from ragrag.benchmark import ExperimentRuntime
from ragrag.generation import AnswerGenerator
from ragrag.settings import ROOT

config = json.loads((ROOT / "configs/round03.json").read_text(encoding="utf-8"))
runtime = ExperimentRuntime(config)
candidate = next(c for c in config["candidates"] if c["name"] == "rewrite_rerank")
system = runtime.system(candidate)
generator = AnswerGenerator(1600)
results = []
try:
    queries = read_jsonl(runtime.data_root / "train.jsonl")[:3]
    runtime.prefetch(queries, rewrite=True)
    for query in queries:
        documents = system.search(query["question"])
        result = {"id": query["id"], "question": query["question"], "gold_pages": query["gold_pages"],
                  "retrieved": [doc.meta["page_id"] for doc in documents[:8]], "trace": system.last_trace}
        if not results:
            result["answer"] = generator.answer(query["question"], documents,
                                                 top_k=8, expand_pages=True)
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    write_json(ROOT / "runs/advanced-smoke.json", results)
finally:
    generator.close()
    system.close()
    runtime.close()
