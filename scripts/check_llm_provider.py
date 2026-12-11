"""One small authenticated availability check before a paid experiment batch."""

import argparse
from datetime import datetime, timezone

from openai import OpenAI

from ragrag.artifacts import write_json
from ragrag.embedding import record_usage
from ragrag.settings import ROOT, provider_settings


def run(args):
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError("Preserve previous provider receipts")
    settings = provider_settings()
    if settings["LLM_MODEL"] != args.expected_model:
        raise ValueError("Configured model differs from the declared experiment")
    receipt = {"time": datetime.now(timezone.utc).isoformat(), "model": settings["LLM_MODEL"]}
    try:
        with OpenAI(api_key=settings["LLM_API_KEY"], base_url=settings["LLM_BASE_URL"],
                    max_retries=0, timeout=30) as client:
            response = client.chat.completions.create(
                model=settings["LLM_MODEL"], messages=[{"role": "user", "content": "Reply with OK."}],
                max_tokens=64)
        usage = response.usage.model_dump() if response.usage else {}
        receipt.update(status="available", usage=usage)
        record_usage({"kind": "provider_health_probe", "model": settings["LLM_MODEL"],
                      "status": "success", "usage": usage})
    except Exception as error:
        # Never save a raw request, credential, endpoint, or arbitrary error body.
        text = str(getattr(error, "body", "")).lower()
        reason = ("insufficient_credits" if "insufficient credits" in text else
                  "quota_or_rate_limit" if getattr(error, "status_code", None) == 429 else
                  "provider_request_failed")
        receipt.update(status="unavailable", error=type(error).__name__,
                       http_status=getattr(error, "status_code", None), reason=reason)
    write_json(output, receipt)
    if receipt["status"] != "available":
        raise SystemExit("Provider unavailable; retained receipt; no batch was started")
    print("Provider accepted the availability request.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-model", required=True)
    parser.add_argument("--output", required=True)
    run(parser.parse_args())
