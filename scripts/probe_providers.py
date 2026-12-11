"""Small real requests; output model identity and usage, never credentials."""

import json
from urllib.parse import urlsplit

import httpx
from openai import OpenAI

from ragrag.artifacts import write_json
from ragrag.embedding import record_usage
from ragrag.settings import ROOT, chat_kwargs, provider_settings


def probe():
    settings = provider_settings()
    result = {}
    with OpenAI(api_key=settings["LLM_API_KEY"], base_url=settings["LLM_BASE_URL"],
                timeout=90, max_retries=0) as client:
        response = client.chat.completions.create(
            model=settings["LLM_MODEL"],
            messages=[{"role": "user", "content": 'Return JSON: {"status":"RAGRAG_DEEPSEEK_OK"}'}],
            **chat_kwargs(settings["LLM_MODEL"], 100, json_mode=True),
        )
        result["llm"] = {"requested": settings["LLM_MODEL"], "returned": response.model,
                         "text": response.choices[0].message.content, "usage": response.usage.model_dump()}
        record_usage({"kind": "deepseek_probe", "model": response.model,
                      "usage": response.usage.model_dump(), "status": "success"})
    base = urlsplit(settings["EMBEDDING_BASE_URL"])
    endpoint = f"{base.scheme}://{base.netloc}/api/v1/services/rerank/text-rerank/text-rerank"
    response = httpx.post(endpoint, headers={"Authorization": f"Bearer {settings['EMBEDDING_API_KEY']}"},
                          json={"model": settings.get("RERANK_MODEL", "qwen3-rerank"),
                                "input": {"query": "2021年经销收入",
                                          "documents": ["2021年经销收入100万元。", "2021年研发人员50人。"]},
                                "parameters": {"top_n": 2}}, timeout=90)
    body = response.json()
    result["reranker"] = {"status": response.status_code, "model": settings["RERANK_MODEL"],
                          "output": body.get("output"), "usage": body.get("usage"),
                          "code": body.get("code")}
    if response.is_success:
        record_usage({"kind": "rerank_probe", "model": settings["RERANK_MODEL"],
                      "usage": body.get("usage", {}), "status": "success"})
    write_json(ROOT / "runs/providers-deepseek.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    probe()
