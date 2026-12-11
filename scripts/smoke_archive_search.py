"""Exercise the real local CLI with networking blocked and persist each response."""

import argparse
import contextlib
import hashlib
import json
import sys

import offline_network

offline_network.block_network()

from ragrag.artifacts import write_json  # noqa: E402
from ragrag.cli import main  # noqa: E402
from ragrag.settings import ROOT  # noqa: E402


def run(args):
    output = ROOT / args.output
    output.mkdir(parents=True, exist_ok=False)
    ledger = ROOT / "runs/api-usage.jsonl"
    before = hashlib.sha256(ledger.read_bytes()).hexdigest()
    question = "金达微2020年无形资产是多少？"
    rows = []
    responses = {}
    cases = [
        ("pending", question, [], "company_confirmation_required"),
        ("confirmed", question, ["--confirm-report", "002626-2020"], "ok"),
        ("wrong_year", question, ["--confirm-report", "002626-2019"], "invalid_company_confirmation"),
        ("confirmed_noise", question+"\n以下辅助内容不参与查询："+"采购、税费、借款；"*20,
         ["--confirm-report", "002626-2020"], "ok"),
        ("deletion_pending", "金威2020年无形资产是多少？", [], "company_confirmation_required"),
        ("deletion_confirmed", "金威2020年无形资产是多少？", ["--confirm-report", "002626-2020"], "ok"),
        ("confirmed_unmarked_views", question+"\n"+"采购、税费、员工、供应商；"*20,
         ["--confirm-report", "002626-2020", "--query-views", "repeated-fields"], "ok"),
    ]
    for name, text, extra, expected_status in cases:
        argv = ["ragrag", "archive-search", text, "--aliases", args.aliases, *extra]
        original_argv = sys.argv
        try:
            sys.argv = argv
            with (output / (name+".json")).open("w", encoding="utf-8") as stream, contextlib.redirect_stdout(stream):
                main()
        finally:
            sys.argv = original_argv
        response = json.loads((output / (name+".json")).read_text(encoding="utf-8"))
        responses[name] = response
        assert response["status"] == expected_status and response["usage"] == {}
        rows.append({"name": name, "argv": argv, "status": response["status"],
                     "documents": len(response.get("documents", [])),
                     "report_id": response.get("retrieval", {}).get("report_id", "")})
    assert any(c["report_id"] == "002626-2020" for c in responses["pending"]["company_candidates"])
    assert responses["confirmed"]["documents"]
    def ranking(result):
        return [(d["page_id"], d["score"]) for d in result["documents"]]

    assert ranking(responses["confirmed"]) == ranking(responses["confirmed_noise"])
    assert all(d["report_id"] == "002626-2020" for d in responses["confirmed"]["documents"])
    assert ranking(responses["confirmed"]) == ranking(responses["deletion_confirmed"])
    view_trace = responses["confirmed_unmarked_views"]["retrieval"]["query_views"]
    assert view_trace["applied"]
    assert set(view_trace["retention"]["original_reserved_pages"]) <= {
        d["page_id"] for d in responses["confirmed_unmarked_views"]["documents"]}
    summary = {"cases": rows, "network_attempts": offline_network.ATTEMPTS,
               "api_usage_unchanged": before == hashlib.sha256(ledger.read_bytes()).hexdigest(),
               "api_usage_sha256": before, "confirmed_noise_ranking_unchanged": True,
               "boundary": "Real CLI parser and local retrieval; no generation, no paid reranker, no HTTP server."}
    write_json(output / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    assert not summary["network_attempts"] and summary["api_usage_unchanged"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--aliases", default="runs/longrun-20261021/archive-aliases-v6/aliases.json")
    run(parser.parse_args())
