"""Cached query expansion; document routing stays tied to the original query."""

import json
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from ragrag.artifacts import fingerprint, write_json
from ragrag.embedding import record_usage
from ragrag.settings import ROOT, chat_kwargs, provider_settings

PROMPT = """为中文企业年报检索改写查询，不回答问题。
输出JSON：{"queries":["精确指标与条件","语义等价的术语表达"]}。
每条不超过80字。省略公司名称和报告年份，保留指标、当期/上期、合并/母公司口径、
对象、单位和因果条件。第一条尽量保留原词，第二条只改写为可信的同义术语。
不能加入未知数值、假想答案或原问题没有的限定。最多两条。"""


class QueryPlanner:
    def __init__(self):
        settings = provider_settings()
        self.model = settings["LLM_MODEL"]
        self.client = OpenAI(api_key=settings["LLM_API_KEY"], base_url=settings["LLM_BASE_URL"],
                             timeout=90, max_retries=2)
        self.identity = [self.model, settings["LLM_BASE_URL"], PROMPT]
        self.directory = ROOT / ".cache/query-plans"
        self.directory.mkdir(parents=True, exist_ok=True)

    def plan(self, question):
        path = self.directory / f"{fingerprint([self.identity, question])}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        reply = self.client.chat.completions.create(
            model=self.model, messages=[{"role": "system", "content": PROMPT},
                                        {"role": "user", "content": question}],
            **chat_kwargs(self.model, 2000, json_mode=True),
        )
        record_usage({"kind": "query_plan", "model": self.model, "usage": reply.usage.model_dump(),
                      "status": "success"})
        parsed = json.loads(reply.choices[0].message.content)
        queries = parsed.get("queries")
        if not isinstance(queries, list) or not queries or any(
            not isinstance(query, str) or not query.strip() or len(query) > 100 for query in queries
        ):
            raise ValueError("Invalid query plan")
        result = {"queries": list(dict.fromkeys(query.strip() for query in queries))[:2],
                  "model": self.model, "question": question}
        write_json(path, result)
        return result

    def prefetch(self, questions, workers=4):
        results = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(self.plan, question): question for question in questions}
            for future in as_completed(futures):
                results[futures[future]] = future.result()
                if len(results) % 20 == 0:
                    print(json.dumps({"query_plans": len(results), "total": len(questions)}), flush=True)
        return results

    def close(self):
        self.client.close()
