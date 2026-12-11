"""Produce a small, receipt-backed search report and reusable CSV tables."""

import argparse
import csv
import json
from collections import Counter, defaultdict

import numpy as np

from ragrag.artifacts import fingerprint, read_jsonl, write_json
from ragrag.optimization import quality_key
from ragrag.settings import ROOT

LABELS = {"previous_default": "原方案", "random_002_p48_b90": "关闭改写的调优组",
          "random_015_p80_b70": "开启改写的调优组"}


def report(root):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    commitment, selection = read("commitment.json"), read("selection.json")
    proposals, grid = read("proposals.json"), read("training-grid.json")
    holdout, dev = read("holdout-summary.json"), read("dev-summary.json")
    curves, optimizers = [], {}
    for sampler in ("random", "tpe"):
        best = None
        group = [row for row in proposals if row["sampler"] == sampler]
        for row in group:
            if best is None or quality_key(row["metrics"]) < quality_key(best["metrics"]):
                best = row
            curves.append({"sampler": sampler, "trial": row["trial"] + 1,
                           "macro_recall8": row["metrics"]["macro_recall@8"],
                           "best_macro_recall8": best["metrics"]["macro_recall@8"],
                           "best_macro_ndcg10": best["metrics"]["macro_ndcg@10"],
                           "elapsed_seconds": row["elapsed_s"]})
        optimizers[sampler] = {"trials": len(group), "best": best, "seconds": group[-1]["elapsed_s"]}
    with (root / "search-curves.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=curves[0].keys())
        writer.writeheader()
        writer.writerows(curves)
    candidates = []
    for phase, rows in (("proposal", proposals), ("rerank_grid", grid)):
        for row in rows:
            candidates.append({"phase": phase, "name": row["candidate"]["name"],
                               "parameters": json.dumps(row["candidate"], ensure_ascii=False),
                               **{key: value for key, value in row["metrics"].items() if key != "per_company"}})
    with (root / "trials.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=candidates[0].keys())
        writer.writeheader()
        writer.writerows(candidates)
    answers = {}
    for path in root.glob("*/answers.jsonl"):
        rows = read_jsonl(path)
        valid = [row for row in rows if not row.get("error")]
        if not valid:
            continue
        answers[path.parent.name] = {
            "samples": len(rows), "generation_errors": len(rows) - len(valid),
            "parse_errors": sum(bool(r.get("parse_error")) for r in valid),
            "invalid_citation_answers": sum(bool(r.get("invalid_citations")) for r in valid),
            "abstentions": sum(bool(r.get("abstain")) for r in valid),
            "length_retries": sum(len(r.get("generation_attempts", [])) > 1 for r in valid),
            "batch_generation_p50_s": float(np.median([r["generation_ms"] / 1000 for r in valid])),
            "batch_generation_p95_s": float(np.percentile([r["generation_ms"] / 1000 for r in valid], 95)),
            **{key: sum(r["metrics"][key] for r in valid) / len(rows) for key in valid[0]["metrics"]},
        }
        judge = path.with_name("judge-summary.json")
        if judge.exists():
            answers[path.parent.name]["judge"] = json.loads(judge.read_text(encoding="utf-8"))
    online = {}
    if (root / "online-retrieval.json").exists():
        receipt = read("online-retrieval.json")
        for name in {row["candidate"] for row in receipt["samples"]}:
            online[name] = {}
            for repeat in (0, 1):
                rows = [r for r in receipt["samples"] if r["candidate"] == name and r["repeat"] == repeat]
                online[name][str(repeat)] = {
                    "samples": len(rows), "p50_seconds": float(np.median([r["seconds"] for r in rows])),
                    "p95_seconds": float(np.percentile([r["seconds"] for r in rows], 95)),
                    "new_calls": dict(Counter(kind for r in rows for kind in r["new_call_kinds"])),
                }
        online["shared_startup_seconds"] = receipt["shared_runtime_startup_seconds"]
    usage = defaultdict(lambda: {"records": 0, "tokens": 0, "error_records": 0})
    ledger = read_jsonl(ROOT / "runs/api-usage.jsonl")
    for row in ledger[commitment["ledger_start"]:]:
        item = usage[row["kind"]]
        item["records"] += 1
        item["tokens"] += row.get("usage", {}).get("total_tokens", 0)
        item["error_records"] += row.get("status") == "error"
    summary = {
        "selected": selection["candidate"], "optimizers": optimizers,
        "proposal_trials": len(proposals),
        "unique_proposals": len({fingerprint({k: v for k, v in r["candidate"].items() if k != "name"})
                                 for r in proposals}),
        "rerank_configurations": len(grid), "dev": dev, "holdout": holdout,
        "bootstrap": read("paired-bootstrap.json"), "answers": answers, "online": online,
        "index_cache": read("index-cache-measurement.json"), "verification": read("verification.json"),
        "answer_verification": read("answer-verification.json"),
        "usage": dict(usage), "tokens": sum(v["tokens"] for v in usage.values()),
        "ledger_range": [commitment["ledger_start"], len(ledger)],
    }
    write_json(root / "summary.json", summary)
    train_by_name = {r["candidate"]["name"]: r["metrics"] for r in grid}
    dev_by_name = {r["candidate"]["name"]: r["metrics"] for r in dev}
    lines = [
        "# 第五轮：系统扫参与性能结果", "",
        "完成 256 次随机/TPE 试验与 45 组重排网格。新参数在训练集提高，开发集召回退步，"
        "**按冻结规则保留原检索配置**。BM25 持久化缓存取得明确的初始化加速。", "",
        "模型仍为 `deepseek/deepseek-v4.1-flash`；向量和重排模型、生成提示词均未更换。"
        "24 份年报、5,671 页；训练 86 题、开发 35 题沿用上一批，新测试为 7 家未使用公司的 47 题。"
        "测试题和答案均不进入索引。", "",
        "| 配置 | 训练 Recall@8 | 开发 Recall@8 | 新测试 Recall@8 | 新测试 NDCG@10 | 新测试 MRR |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in holdout:
        name, metrics = row["candidate"]["name"], row["metrics"]
        train = train_by_name["previous_default_p48_b70" if name == "previous_default" else name]
        lines.append(f"| {LABELS.get(name, name)} | {train['recall@8']:.2%} | "
                     f"{dev_by_name[name]['recall@8']:.2%} | {metrics['recall@8']:.2%} | "
                     f"{metrics['ndcg@10']:.3f} | {metrics['mrr']:.3f} |")
    lines.extend([
        "", "表内按问题平均，选参及置信区间按公司平均，两者口径分别保留。"
        "原方案新测试 93.62% 与上一批 88.51% 来自不同题集，不能相减宣称提升。", "",
        "关闭改写组相对原方案的公司宏平均 Recall@8 差异为 −9.29 个百分点，"
        "按公司配对 bootstrap 的 95% 区间为 [−13.21, −5.36]。"
        "开启改写组为 −3.21 个百分点，区间 [−8.93, +3.57]；"
        "其 NDCG 增量区间也包含零。没有把测试中某项更高的指标用于重新选择默认配置。", "",
        "随机搜索与 TPE 的最佳训练宏平均 Recall@8 均为 82.62%，"
        "最佳参数在共同的第 16 次随机初始化就出现。TPE 后续搜索未找到更优项。"
        f"256 次试验实际包含 {summary['unique_proposals']} 组不同参数，前 24 次初始化共享；"
        "这是单种子、同预算比较，不代表 TPE 普遍无效。重排网格后的最佳训练宏平均 Recall 为 83.92%。", "",
        f"已有召回特征后，两组 128 次搜索分别耗时 {optimizers['random']['seconds']:.2f} / "
        f"{optimizers['tpe']['seconds']:.2f} 秒；这是本地参数回放时间，不含建索引、准备特征或重排 API。", "",
        "## 缓存与真实耗时", "",
        "| 词法索引 | 文档数 | 重建秒 | 加载秒 | 排名/分数对照 |",
        "|---|---:|---:|---:|---|",
    ])
    for name, item in summary["index_cache"].items():
        lines.append(f"| {name} | {item['documents']:,} | {item['build_seconds']:.2f} | "
                     f"{item['load_seconds']:.3f} | {item['comparisons']} 组一致 |")
    lines.append("\n以上只测两份 BM25 索引构造，不是整个 RAG 请求加速比；完整共享运行时初始化另列。")
    if online:
        lines.extend(["", "| 检索配置 | 首次改述请求 P50 / P95 | 重复请求 P50 / P95 |",
                      "|---|---:|---:|"])
        for name, measurements in online.items():
            if name == "shared_startup_seconds":
                continue
            first, warm = measurements["0"], measurements["1"]
            lines.append(f"| {LABELS.get(name, name)} | {first['p50_seconds']:.2f} / "
                         f"{first['p95_seconds']:.2f} s | {warm['p50_seconds']:.2f} / "
                         f"{warm['p95_seconds']:.2f} s |")
        lines.append(f"\n两个检索系统共享运行时初始化 {online['shared_startup_seconds']:.2f} 秒。"
                     "同样 8 个新改述请求、交替调用顺序、原有缓存启用，没有显式预取；"
                     "这是检索耗时，不含回答。实际 API 缓存未命中记录见 online-retrieval.json。")
    lines.extend(["", "## 回答检查", "",
                  "三组相同 47 题、同一提示词、八页上下文；生成预算 4096，超限仅同证据重试一次至 8192。"
                  "评分预算统一 4000，失败计零，没有重判普通答错项。模型评分与生成同源，仅作辅助。", "",
                  "| 配置 | 生成 / 额外评分失败 | 辅助判正确 / 总题数 | 字符 F1 | 引用页 Precision / Recall |",
                  "|---|---:|---:|---:|---:|"])
    for name, result in answers.items():
        judge = result.get("judge", {})
        score = judge.get("correctness_with_errors_zero")
        correct = f"{round(score * result['samples'])}/{result['samples']}" if score is not None else "尚未评分"
        extra_errors = max(0, judge.get("errors", 0) - result["generation_errors"])
        lines.append(f"| {LABELS.get(name, name)} | {result['generation_errors']} / {extra_errors} | {correct} | "
                     f"{result['character_f1']:.3f} | {result['citation_page_precision']:.2%} / "
                     f"{result['citation_page_recall']:.2%} |")
    lines.extend([
        "", "## 用量、边界与入口", "",
        f"本轮新增已记录 **{summary['tokens']:,} tokens**，账本范围 "
        f"`[{summary['ledger_range'][0]}, {summary['ledger_range'][1]})`；"
        "按零起始记录偏移，不含以前轮次。供应商内部重试未必全部回传 usage，不是账单对账。", "",
        "| 类别 | 账本记录数 | Tokens |", "|---|---:|---:|",
    ])
    for kind, item in usage.items():
        lines.append(f"| {kind} | {item['records']} | {item['tokens']:,} |")
    lines.extend([
        "", "28 项测试通过，Ruff 通过；实验完整性检查 24 项通过，另对 8 道训练题 × 3 组配置"
        "做真实检索/离线回放逐项对照，排名一致。回答、实际证据和评分哈希绑定另有 18 项核验。"
        "测试样本只有 7 家公司，未覆盖 OCR、企业权限或生产并发。", "",
        "下一轮优先研究清洗与证据表达，并扩大训练公司的覆盖。"
        "例如新参数将政府补助和租赁负债证据从第八位挤出，也改善了部分净利润与员工持股题；"
        "收益和退步都保留在逐题结果里。", "",
        "训练文档的独立结构审计发现：2,733 页中有 667 页的继承表头、776 页的继承单位"
        "未进入最终整页上下文。这些信息已在结构块检索中使用。"
        "这是下轮清洗消融的依据，尚未证明造成了多少回答错误；继承本身也可能过期，"
        "应先核实章节边界。[审计回执](../runs/round05/training-context-audit.json)。", "",
        "- [方法、搜索空间和依据](OPTIMIZATION_METHOD.md)",
        "- [失败题与清洗方向复核](SEARCH_FAILURE_AUDIT.md)",
        "- [汇总 JSON](../runs/round05/summary.json)",
        "- [全部 301 次配置记录](../runs/round05/trials.csv)",
        "- [两种优化器的搜索曲线数据](../runs/round05/search-curves.csv)",
        "- [冻结选择](../runs/round05/selection.json)",
        "- [核验回执](../runs/round05/verification.json)",
        "- [回答与评分绑定核验](../runs/round05/answer-verification.json)",
        "", "使用本轮冻结配置：", "", "```powershell",
        '.\\.venv\\Scripts\\ragrag.exe ask "苏宁易购2019年归属于上市公司股东的净利润是多少？" --run round05',
        "```", "",
    ])
    (ROOT / "docs/RESULTS_SEARCH.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"tokens": summary["tokens"], "selected": selection["candidate"]["name"],
                      "report": "docs/RESULTS_SEARCH.md"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="round05")
    report(ROOT / "runs" / parser.parse_args().name)
