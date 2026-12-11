# 代码怎么读

先看 `cli.py`，再看 `advanced.py`：命令入口读取冻结的实验配置，Haystack 管道负责检索，生成和 Agent 复用同一组证据。参数留在 JSON，API 密钥只从本机配置读取。

```text
cli.main → ExperimentRuntime.system
  → MultiStageRetriever.search
      识别原问题中的公司、年份 → 限定报告
      可选 QueryPlanner.plan → 原问题及等价检索词
      Pipeline.run
        child：800 字符块 → 向量缓存 / Qdrant
        tables：章节与表格块 → 中文 BM25
        page：完整页面 → 中文 BM25
        page_fusion：每路每页计一次排名 → 合并候选
      CachedReranker：Qwen3 相关性评分 → 与原召回排序融合
  → AnswerGenerator.answer
      前 8 个不同父页 → DeepSeek v4.1 Flash → 回答、引用、耗时、用量
```

| 文件 | 入口 | 职责 |
|---|---|---|
| `prepare.py` | `prepare_dataset`、`parse_report` | 选择公司和年份，解析公开 TXT，保留来源页码，冻结数据哈希 |
| `cleaning.py` | `build_chunks` | 字符规范化、页边噪声清理、中文切块；原始页另存 |
| `structure.py` | `annotate_pages`、`structured_chunks` | 继承章节、报表口径、单位和续表表头；保留表格行边界 |
| `structure.py` | `page_rank_fusion` | 按页融合，防止同页多个碎块重复占位 |
| `retrieval.py` | `RetrievalSystem` | 基础 BM25 / 向量 / 混合检索，保留作对照 |
| `advanced.py` | `MultiStageRetriever` | 报告路由、三路召回、候选融合、重排接线 |
| `reranking.py` | `CachedReranker` | 专用重排 API、结果校验、SQLite 缓存和排序权重 |
| `planning.py` | `QueryPlanner` | DeepSeek 等价查询改写；可独立关闭 |
| `generation.py` | `AnswerGenerator` | 整页证据、财务口径提示、结构化回答、引用 ID 校验 |
| `agent.py` | `run_agent` | 原生 Haystack Agent 的搜索、读页、Decimal 计算工具 |
| `benchmark.py` | `optimize`、`holdout` | 训练/开发选择、源码冻结、一次测试和逐题回答对照 |
| `metrics.py` | `retrieval_metrics`、`answer_metrics` | Recall、NDCG、MRR、字符 F1、引用页匹配 |
| `embedding.py`、`settings.py` | `EmbeddingService`、`provider_settings` | 向量缓存、用量记录、分开的生成与向量凭证 |

一次改参数的流程：

```powershell
# 复制一份配置，调整 pool_size / blend / rewrite，使用新的实验名称
.\.venv\Scripts\ragrag.exe sweep --name next-dev --config configs/round04.json
# 看 train-summary、dev-summary 和逐题记录，再决定是否冻结
```

`blend=0.7` 表示原召回排名占 70%、重排排名占 30%；融合的是倒数排名，不能理解成原始相关性分数加权。同样的查询/文本/重排模型只付费评分一次。`rewrite` 增加两条查询，是否启用由开发集比较决定。

`generation.py:run_chat_budgeted` 处理输出超限：保留相同提示词和证据，最多重试一次，预算翻倍但不超过 16384。当前配置是 4096 → 8192；认证等无关异常不会被它重试。失败响应的 usage 另记账，回答内的 `generation_attempts` 留下预算与尝试次数。恢复批次仅补首轮失败，原始成功回答逐条不变。

`scripts/judge_answers.py --resume` 只补缺失评分，先核对原回答哈希、模型和提示词。`judge_recovery.py` 保留原有有效判分（包括判错），不会通过重复评分挑选更高分。

**改清洗**：先改 `cleaning.py` 或 `structure.py`，保留页 ID、表格负号、单位和原文。原始页不覆盖；同样的数据可以回放，查看哪些证据丢失或被错误继承。

**接文档**：先转换成 `pages.jsonl` 协议，再复用后面的管道。当前输入是别人从 PDF 提取的 TXT，不能用这些结果宣称 OCR 已经做好。规则推断的章节和报表口径是辅助线索，仍需对照正文。

**解释结果**：检索记录保留候选页、路由范围、查询变体、重排分数、原排名和逐题指标；回答保留实际上下文、引用、截断情况与 token。测试集打开后不再用于选参数，下轮泛化测量要准备新公司。

**Agent 工具**：`search_documents` 返回有来源的片段；`read_page` 只读取此前检索出的页；`calculate` 用 AST 和 Decimal 执行四则运算。公司年份过滤是检索范围，不能代替企业身份权限。

本机使用 Qdrant local，同一索引一次由一个进程打开。公开批次的结果不证明生产并发能力。上游 Haystack 没有修改，冻结源码保存在每轮的 `source.zip`。

## 第五轮新增入口

系统扫参用 `scripts/search_retrieval.py`：`tune()` 依次缓存训练召回、运行随机/TPE 搜索、扫描重排网格，再在开发集冻结选择；`holdout()` 只执行一次新公司测试。具体空间在 `suggest()`、`POOLS` 和 `BLENDS`。

线上和实验共用 `advanced.fuse_candidates()` 与 `reranking.blend_ranks()`；`optimization.py` 提供轻量回放、公司宏平均和配对区间。`ChineseBM25Retriever` 按文档内容和参数识别落盘索引，加载缓存时使用 BM25S mmap。`scripts/audit_search.py` 检查源码、数据、公司隔离、计分以及真实检索回放一致性。

当前默认参数仍是上一轮的改写 + 48 页候选 + 70% 原召回排名。新候选没有通过开发集 Recall 门槛。完整结果见 [第五轮报告](RESULTS_SEARCH.md)，方法和下一步清洗实验见 [参数研究方法](OPTIMIZATION_METHOD.md)。
