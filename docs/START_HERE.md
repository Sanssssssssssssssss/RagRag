> 这是历史实验的使用说明。全新安装先运行 [README 示例](../README.md#快速运行)。下文的 `runs/` 数据与缓存从 [历史快照](RESTORE.md#恢复完整历史状态) 取回。

本项目可用于公开企业资料的经营查询、采购付款条款核对和财务来源计算。Haystack、DeepSeek v4.1 Flash、Qwen3 重排及既有向量栈继续保留。本轮改动集中在原文恢复、报告定位、证据组织、数值核验和实验可复现性。

后续先做离线回归，运行 `.\.venv\Scripts\python.exe -m pytest -q` 即可；测试进程禁止联网。本机已设置 `RAGRAG_CACHE_ONLY=1`，现行代码的embedding与重排组件只读取已有结果，缺项直接报错。新文本、切块变化或新查询可能缺缓存；这时先保留失败，不补建。下文真实问答、生成评测和续跑入口会消耗DeepSeek额度，不属于离线测试。历史冻结源码没有新增保护，应继续保留作历史证据。

现行代码已增加查询格式处理、跨年份公司歧义检查、公司错字候选确认和明确排除的尾部处理。逐个问题的尝试与剩余失败见[问题台账](ISSUE_LOG.md)；此前[模糊输入与并发诊断](QUERY_ROBUSTNESS.md)及十小时报告中的274题成绩属于各自冻结版本。未标注噪声和自由会话式澄清仍未解决。

最新[离线压力成绩](PRESSURE_20261023.md)包括3,279条完整输入回放、缓存容量对照、18,600次固定速率到达及长输入失败。8报告工作集缓存2→8吞吐约提高13倍，22报告约1.9倍；同时保留过载拒绝和内存中止，未作为生产服务验收。所有RAG外部API调用为0。

当前可用下面的本地命令查看公司候选与检索页，`archive-search`只执行词法检索，不调用模型API。第一条返回候选；确定目标公司后，在第二条中填入候选返回的`report_id`。这里示例选择金达威2020年报告。

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$ragAliasPath = 'runs/longrun-20261021/archive-aliases-v6/aliases.json'
.\.venv\Scripts\ragrag.exe archive-search "金达微2020年无形资产是多少？" --aliases $ragAliasPath
.\.venv\Scripts\ragrag.exe archive-search "金达微2020年无形资产是多少？" --aliases $ragAliasPath --confirm-report 002626-2020
```

调用方处理`company_confirmation_required`并展示`company_candidates`；用户选择后带原问题和`--confirm-report`重发。程序重新核对当前问题、公司候选和年份，非法选择返回`invalid_company_confirmation`。`archive-ask`和`archive-calculate`也支持该参数，但确认后会进入原有模型流程并可能消耗额度。本轮实际验证使用`archive-search`，没有运行付费回答。

2026-10-23新增本地重复字段视图候选，默认关闭。下面显式开启，仍只做词法检索；真实公司漏字也可先返回完整候选再确认。实验收益、误删反例和标注问题见[本轮研究记录](OFFLINE_RESEARCH_20261023.md)。

```powershell
$ragQuestion = "金达威2020年无形资产是多少？`n" + ("采购、税费、员工、供应商；" * 20)
.\.venv\Scripts\ragrag.exe archive-search $ragQuestion --aliases $ragAliasPath --query-views repeated-fields --output runs/my-local-search.json
```

`retrieval.query_views`记录原问题、辅助问题、重复区间、融合权重及保留页。原查询前2页保留在候选前8页中；复杂清单或口径触发保护时直接沿用原算法。输入包含两个真实公司、范围缺失时仍应澄清。API形式为`ArchiveRetriever(..., candidate={"rerank": False, "query_views": "repeated-fields"})`，查询和关闭方式保持现有接口。

当前配置的DeepSeek服务返回余额不足，新的回答调用需要先恢复服务额度；已有回执和离线来源核验可直接查看。

先看 [结果与限制](RESULTS_LONGRUN.md)，再按下面的入口读代码。详细参数和历史实例在 [LONGRUN_CODE_GUIDE.md](LONGRUN_CODE_GUIDE.md)。

| 顺序 | 入口 | 主要工作 |
|---|---|---|
| 1 | `src/ragrag/cli.py` | CLI 参数转为问答或计算服务调用 |
| 2 | `query_focus.py`、`company_suggestions.py`、`report_scope.py`、`archive.py` | 处理明确排除内容；按来源别名生成公司候选并确认；根据年份定位资料，默认驻留两份报告 |
| 3 | `cleaning.py`、`structure.py` | 保护单位、勾选事实；构建子块、结构块和整页 |
| 4 | `advanced.MultiStageRetriever`、`archive.ArchiveRetriever`、`reranking.py` | 多路召回、按页融合、专用重排；保留候选和实际排序 |
| 5 | `archive_qa.py`、`generation.py` | 组织证据、调用模型、保存引用和用量；检查引用 ID 是否存在 |
| 6 | `numeric_qa.py`、`numeric_evidence.py`、`statement_scope.py` | 模型只选原始单元格；程序验表头、单位、口径及续表，再用 Decimal 运算 |
| 7 | `recovered_sources.py`、`source_repair.py`、`pdf_layout.py` | PDF/OCR 来源替换；校验公司年份、页序、原文件哈希和保留页原始行 |

引用 ID 存在不代表回答事实正确；金额来自合法单元格也不保证模型选对科目和年份。因此检索、回答、来源和计算分别验收。

从项目根目录运行自然问答，显式使用本轮保留的八页、baseline 提示：

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$ragAliasPath = 'runs/longrun-20261021/archive-aliases-v6/aliases.json'
.\.venv\Scripts\ragrag.exe archive-ask `
  "中国交建2021年年报对工程施工合同收款安排是怎么说明的？" `
  --aliases $ragAliasPath --edge-policy facts --context-pages 8 `
  --prompt-profile baseline --no-source-context --capture-evidence `
  --output runs/my-archive-answer.json
```

财务计算使用已经完成口径对照的组合：

```powershell
.\.venv\Scripts\ragrag.exe archive-calculate `
  "金达威2019年年报，合并财务报表本期的资产总计是多少？" `
  --aliases $ragAliasPath --selection-profile report-scope-v1 `
  --verify-statement-scope --include-statement-pages `
  --statement-context-policy scope-all --statement-context-limit 16 `
  --output runs/my-calculation.json
```

这道计算的实际回执为 4,698,547,098.55 元。金额计算允许原始表格；尚未核验转录的 OCR 数值会被拒绝。`--include-scope-ranges`、`--index-table-columns` 是可选实验，完整结果见结果报告。

服务进程复用 `ArchiveQA` 或 `NumericQA` 实例即可复用报告缓存；每题重新启动 CLI 不保留内存缓存。多报告比较使用 `archive-ask --reports 公司代码-年份 公司代码-年份 --pages-per-report 4`，各报告分别检索并保留自己的引用。

应用内调用可以直接从这里开始，`source_context=False` 对应上述 `--no-source-context`：

```python
from pathlib import Path
from ragrag.archive_qa import ArchiveQA

with ArchiveQA(
    aliases_path=Path("runs/longrun-20261021/archive-aliases-v6/aliases.json"),
    edge_policy="facts", context_pages=8, prompt_profile="baseline",
) as service:
    result = service.ask(
        "中国交建2021年年报对工程施工合同收款安排是怎么说明的？",
        capture_evidence=True, source_context=False,
    )
```

这个调用会使用配置中的真实模型额度。`result` 保存回答、引用、检索页序和用量；业务端应同时处理 `source_unavailable`、`insufficient_evidence` 等状态。当前服务参数默认仍允许补充表头来源，复现保留组时需像示例一样明确关闭。

原文不直接改写。来源处理保存为 overlay，再通过 `--recovered-manifest` 或 `--recovered-catalog` 显式接入。流程及逐页证据见 [SOURCE_REPAIR.md](SOURCE_REPAIR.md)。接入新的企业资料，首先实现带文档身份、版本、页码和原文哈希的读取适配；现有年报公司年份路由需要随文档类型调整。企业权限、制度生效版本和生产并发尚未验收。

本轮19份恢复来源已打包为 [普通目录](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)。在 `archive-ask` 命令中附加下面的参数即可接入，例如查询中国石油2021年的审计事项：

```powershell
--recovered-catalog runs/longrun-20261021/recovered-sources-catalog-v3.json
```

[单元格候选目录](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12) 相对普通目录只改变19页。它通过来源完整性和检索检查，尚无新回答收益证据，作为可选候选保留。目录中的OCR金额仍会被已验源计算器拒绝。

实验脚本放在 `scripts/`；运行时用 `run_frozen.py` 保存源码、参数及输入哈希，结果写入新的 `runs/` 目录。数值汇总区分正确原单元格、错误金额、同值其他来源、拒算和执行失败。使用公司互斥的 train/dev/test，重复调用不当作新的独立公司样本。

最终新公司检索已完成；DeepSeek 余额不足使最终生成和判分尚未运行。恢复额度后，可先检查固定输入，再继续原模型、原参数：

```powershell
.\scripts\continue_longrun_holdout.ps1
.\scripts\continue_longrun_holdout.ps1 -Execute
```

第一条只校验八份输入；第二条先发送一次小请求检查服务，再运行四个剩余阶段。预检失败会停止，旧结果和冻结源码保持可追溯。该入口已实际验证能在余额不足时阻止整批生成。

输出目录已经存在时，使用 `-OutputDirectory runs/longrun-20261021/final-holdout-continuation-v2` 指定新目录，保留上一轮预检或执行记录。
