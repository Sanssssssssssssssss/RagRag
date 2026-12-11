<h1 align="center">RagRag</h1>

<p align="center"><strong>带原文证据的中文企业年报检索</strong></p>

<p align="center">
  <a href="#快速运行">快速运行</a> ·
  <a href="#检索怎么做">检索怎么做</a> ·
  <a href="#实测结果">实测结果</a> ·
  <a href="docs/RESTORE.md">数据与恢复</a>
</p>

比如问「金达威 2020 年无形资产是多少」，RagRag 先定位公司和年份，再从那份年报中检索表格、章节和整页。结果带报告 ID、页码和原文。公司名称写错时，系统列候选，等用户确认后再查。适合用来研究财务口径、合同付款条款和跨年度经营数据。

项目以 Python 3.13 和 Haystack 3.4.0 为基础。年报清洗、来源恢复、检索和评测均有可追溯的代码与实验记录。可选的模型流程使用 DeepSeek v4.1 Flash 生成带引用回答，支持检索、原文阅读和计算工具。

## 快速运行

在 Windows PowerShell 中，准备 Git、Python 3.13 和 [uv 0.13.3 或兼容版本](https://github.com/astral-sh/uv/releases/tag/0.13.3)。

```powershell
git clone https://github.com/Sanssssssssssssssss/RagRag.git
Set-Location RagRag
.\scripts\bootstrap.ps1
.\.venv\Scripts\python.exe scripts/demo_offline.py
```

安装时下载依赖。演示用两份虚构年报实际运行本地检索，无需语料下载或模型密钥。输出包括四个检查结果：

| 输入 | 结果 |
|---|---|
| 澄川装备 2024 年营业收入 | 命中报告 `990001-2024` 第 2 页 |
| 公司名误写成「澄川装贝」 | 返回候选 `990001-2024`，等用户确认 |
| 确认该候选 | 重新命中同一证据页 |
| 同问澄川装备和云岚电力 | 请求明确报告范围 |

要查询真实年报，可按[数据与恢复指南](docs/RESTORE.md#从公开源码重建)下载校验过的 FinGLM 归档、生成公司别名并运行 `archive-search`。

## 检索怎么做

```mermaid
flowchart LR
    A[年报 TXT / PDF] --> B[清洗与来源校验]
    Q[中文问题] --> C[定位公司和年份]
    B --> D[报告内候选]
    C --> D
    C --> F[名称不明确时等待确认]
    D --> E[子块、结构块、整页召回]
    E --> G[按页融合与证据输出]
    G --> H[可选重排 / 回答 / 单元格计算]
```

- `src/ragrag/` 内有清洗、范围确认、三路召回与引用组织。金额计算使用验过表头、单位和口径的原始单元格。
- `scripts/` 内有语料下载、参数搜索、离线压力测试和恢复入口。实验将输入、源码哈希与逐条结果冻结，保留失败样本。
- `tests/` 内有来源校验、歧义处理、检索和数值计算的回归测试。测试期间禁用网络。

[代码调用路径](docs/LONGRUN_CODE_GUIDE.md) · [来源恢复](docs/SOURCE_REPAIR.md) · [问题处理历程](docs/ISSUE_LOG.md)

## 实测结果

| 验证范围 | 结果 |
|---|---:|
| FinGLM TXT 全库格式审计 | 11,587 份年报，2,494,825 页 |
| 10 家新公司，274 道检索题 | Recall@8 89.78% → 93.43%，含 Qwen3 重排 |
| 3,279 条离线输入回放 | 标准 82.44%，口语 81.06%，指标错字 79.17% Recall@8 |
| 8 份报告、2 个进程，缓存 2 → 8 份 | 约 6.1 → 77–81 次检索/秒，排序一致 |

274 题的成绩衡量证据召回。压力测试复用了已有输入，包含 18,600 次固定速率到达。缓存装不下全部报告时，吞吐收益会变小。无标记的 32k 字符重复噪声仍会漏召回。详细分母、过载表现和失败项见 [全库与新公司结果](docs/RESULTS_LONGRUN.md) 和 [离线压力测试](docs/PRESSURE_20261023.md)。

## 数据与恢复

公开仓库包含源码、依赖锁、配置样例和研究报告。真实语料来自 [FinGLM](https://github.com/MetaGLM/FinGLM) 和 [CFQA](https://github.com/ygan/CFQA)，按上游版本与校验值获取。项目所有者可从 GitHub 私有快照取回历史实验和付费缓存，恢复时从 FinGLM 下载年报原包。步骤见 [恢复指南](docs/RESTORE.md)。
