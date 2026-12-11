本轮新增两个入口：`archive-ask` 做有来源的问答和多报告比较，`archive-calculate` 做原文单元格计算。它们先定位公司和报告年份，再按需加载报告、检索证据。内存最多驻留两份报告。原有 `ask --run` 使用冻结实验里的 Qdrant 混合检索配置。

```text
cli.py → ArchiveQA.ask / compare
  → ReportScope：公司别名、股票代码、报告年份
  → ReportArchive：读取原 TXT，或验证后使用 PDF/OCR overlay
  → ArchiveRetriever：按需清洗、切块，维护报告 LRU
  → MultiStageRetriever：子块、结构块、整页 BM25 → 按页融合
  → CachedReranker：Qwen3 重排 → 与原排序融合
  → assemble_evidence（可选）：补充有独立引用的表头/单位来源
  → AnswerGenerator：DeepSeek、实际上下文、引用检查、用量
```

| 修改目标 | 代码入口 | 需要保留的约束 |
|---|---|---|
| 接入企业文档 | `prepare.parse_report`、`recovered_sources.RecoveredSources` | 页 ID、公司、年份、原文件哈希、物理页码 |
| 清洗页边噪声 | `cleaning.build_chunks` | 原文独立保存；`facts` 保护有意义的勾选项、单位和事实 |
| 处理续表 | `table_context.annotate_table_context` | 表头/单位必须记录原始页、原始行及适用范围 |
| 控制检索规模 | `archive.ArchiveRetriever` | 报告按需加载；LRU 上限；不同报告的 BM25 统计分别计算 |
| 改块长、重叠量 | `ArchiveRetriever(chunk_chars=800, overlap=120)` | 在训练公司选择，再到开发公司验证 |
| 改召回/重排参数 | `archive.ARCHIVE_CANDIDATE` | 留下完整候选页及逐题回退，不凭单次分数替换默认 |
| 补齐来源 | `evidence.assemble_evidence` | 外页内容使用外页自己的引用；中间续表页可选补齐 |
| 财务计算 | `numeric_evidence.calculate_from_evidence` | 模型只选单元格，数值取原文，Decimal 运算；空白、缺单位、不同币种拒算 |
| 计算服务 | `numeric_qa.NumericQA.ask` | 续表中间页也要入证据；显式页码限制操作数，辅助页只证明表头和单位 |
| 选择性修复 PDF | `source_repair.page_repair_reasons` | 原文缺失比例或原生文字能逐字符证明的数字粘连；未选中页逐行等于原始归档 |
| 定向恢复 CID 页 | `scripts/prepare_partial_cid_overlay.py` | 只识别原归档中含 CID 的页；核对渲染清单、图片哈希、OCR 版本与页号 |
| 读显式 PDF 页码 | `requested_pdf_pages`、`honor_pdf_page=True` | 使用物理 PDF 页码；一次最多八页，不能猜印刷页码 |
| 比较多份报告 | `ArchiveQA.compare` | 显式选择 2–6 份报告，每份有自己的检索额度与引用 |
| 检查输出 | `generation.AnswerGenerator` | 记录真实证据、截断、无效引用、失败与 token；引用 ID 合法不代表事实正确 |

运行一个问题：

```powershell
# 在 RagRag 仓库根目录运行
$env:PYTHONIOENCODING = 'utf-8'
$ragAliasPath = 'runs/longrun-20261021/archive-aliases-v6/aliases.json'

.\.venv\Scripts\ragrag.exe archive-ask `
  "中国中铁2021年的新签合同总额和境外新签合同额分别是多少？" `
  --aliases $ragAliasPath --capture-evidence --edge-policy facts `
  --context-pages 8 --prompt-profile baseline --no-source-context `
  --output runs/my-archive-answer.json
```

使用重提取的中建原文做跨年比较：

```powershell
.\.venv\Scripts\ragrag.exe archive-ask `
  "比较中国建筑2020年和2021年房建与基建新签合同额，统一为亿元。" `
  --aliases $ragAliasPath --reports 601668-2020 601668-2021 `
  --recovered-manifest runs/longrun-20261021/cscec2020-hybrid-v1/manifest.json `
  --recovered-manifest runs/longrun-20261021/cscec-hybrid-v1/manifest.json `
  --capture-evidence --output runs/my-comparison.json
```

按原始单元格计算，输出同时保留操作数、表头与单位来源：

```powershell
.\.venv\Scripts\ragrag.exe archive-calculate `
  "兆易创新2020年年报PDF第166页，表格“会议费”这一行的“本期发生额”折合多少万元？保留两位小数。" `
  --aliases $ragAliasPath --honor-pdf-page `
  --output runs/my-calculation.json
```

这道实际问题的第 166 页是研发费用会议费 1,800 元，换算为 0.18 万元。第 165 页另有管理费用会议费；指定页码时不能用它替代。`calculated_from_source_cells` 表示来源单元格、单位和运算已检查，仍不保证模型对任意问法选对了科目。

PDF 接入分三步：`probe_pdf_recovery.py` 保存原文件与哈希；`prepare_native_pdf.py` 提取原生文字及位置并标出低文字量页；需要时用 `render_pdf_pages.py`、`benchmark_rapidocr.py` 识别这些页，再由 `merge_pdf_ocr_overlay.py` 合并。扫描件可直接经 `prepare_ocr_overlay.py` 打包。OCR 使用独立 `.venv-ocr`，主运行环境不增加 OCR 引擎依赖。

已有可用 TXT 时，可先通过 `prepare_selective_pdf_overlay.py` 生成选择性修复候选。加载器校验原文件哈希、物理页序、公司年份，以及所有保留页的原始行。全量重提取和选择性替换都要再测检索与回答；提取字符更多本身不能证明效果更好。

CID 局部损坏使用另一条路径：`audit_unmapped_glyphs.py` 从原归档选页 → `render_pdf_pages.py --pages ...` → 独立 OCR 环境 → `prepare_partial_cid_overlay.py`。它要求输入覆盖全部受影响页，其他页使用 `archive_text` 保留。全扫描件继续识别完整 PDF；两种来源最终都交给 `RecoveredSources.read` 检查。`audit_recovery_catalog.py` 逐份校验合并目录，`benchmark_source_retrieval.py` 保存实际候选页，`summarize_source_retrieval.py` 显式报告有数值要求的题数。

`pages.jsonl` 的基本结构是报告元数据、`page_id`、物理页码和 `rows`。原 TXT 表格行保留 `|` 与空列；PDF/OCR 行额外保留文字框。坐标帮助模型核对列，不能把坐标数字当财务数值。尚未独立复核的 OCR 单元格不会进入“原文单元格 + Decimal”计算器。

实验通过 `scripts/run_frozen.py` 启动，保存当时的代码与配置。后续修改不会改变正在运行的实验。每组记录逐题结果、原始失败、请求上下文和用量。

`runs/api-usage.jsonl` 保留兼容日志；新的 `runs/api-usage-events/` 按进程独立记录每次事件，避免并发追加丢失。`usage.read_usage_ledger` 用事件 ID 合并去重，并列出旧日志损坏行。运行 `python scripts/report_usage.py --output runs/usage-receipt.json` 可生成用量回执。它记录供应商返回的 token，不等同于账单；无法恢复的旧记录不能计入精确总量。默认参数与本轮候选的验收结果应以最终结果报告为准。

当前全档案入口使用报告内 BM25 与专用重排。新批次向量补建受到已有 embedding 账户额度不足的限制，因此不能把这批结果描述为全档案稠密检索验收。公开年报验证也不覆盖企业身份权限、生产并发或制度生效版本。

长时间服务应复用 `ArchiveQA` 或 `NumericQA` 实例；`max_loaded_reports` 控制驻留报告数量。实际 2,560 次容量对照见 `CACHE_PERFORMANCE.md`。顺序实例中的 LRU 和追踪状态会变化，并发工作进程应各自持有实例。

单报告问答参数现在可从命令行设置：`--context-pages 4` 控制主证据页数，`--no-source-context` 关闭额外表头摘录，`--cache-reports 4` 控制驻留报告数。默认仍是 8 页、补充表头、驻留 2 份。多报告比较使用自己的 `--pages-per-report` 额度。

实际入口回执 `cli-context4-smoke-v1.json` 记录了四页上下文，正确引用中国交建 2021 年报第 17 页的预付款 10%–30%、结算后 1–3 个月付款。缓存容量影响复用实例；每题重新启动 CLI 时不会保留上一进程的内存缓存。

扫描单元格重组入口是 `ocr_cell_layout.py`。它只合并同一图像闭合单元格内的竖向数字片段，要求至少一个跨行格式证据、足够置信度、裁剪识别字符完全一致，并检查新旧字符守恒。原片段、框坐标和置信度仍随输出保留；两个完整金额、低置信度、跨边框或识别分歧均不合并。`reassemble_ocr_wrapped_numbers.py` 负责生成独立 overlay，`audit_ocr_cell_agreement.py` 用另一识别引擎核对原图，分歧不会自动改写数字。

数值口径核对位于 `statement_scope.py`。`NumericQA(..., selection_profile="report-scope-v1", verify_statement_scope=True)` 会在模型选择后检查问题明确要求的合并/母公司口径，并要求原始报表标题和中间页实际存在于证据。缺标题或口径冲突时拒算。默认关闭；它不能保证模型选对任意科目或年份。

对应 CLI 参数为 `archive-calculate --selection-profile report-scope-v1 --verify-statement-scope`。真实回执 `cli-scope-smoke-v1.json` 得到天迈科技 2021 年母公司现金净增加额 −10,408,399.56 元，同时引用第 108 页标题和第 109 页单元格。合并报表另有 −403,836.02 元，不能因科目同名而替代。

长任务中断后，`experiment_resume.py` 校验问题、模型、提示、输入哈希和关键源码。已完成回答原样保留，包括错答、解析失败和内容过滤；本轮只恢复套餐窗口限流及未完成任务。新运行使用新目录和冻结源码，原始失败不覆盖。`run_experiment_queue.py` 负责按声明的开始时间和并发上限运行固定任务，不会根据分数偷偷重试。

八份完全缺正文的扫描年报已恢复，共 1,745 个物理页。用显式目录接入：

```powershell
.\.venv\Scripts\ragrag.exe archive-ask `
  "弘宇股份2020年年报中，公司聘请的会计师事务所及签字会计师分别是谁？" `
  --aliases $ragAliasPath --edge-policy facts --capture-evidence `
  --recovered-catalog runs/longrun-20261021/recovered-scans-catalog-v1.json `
  --output runs/my-scanned-answer.json
```

目录绑定每份 overlay、原 TXT 和 PDF 的哈希；当前使用高清坐标 OCR。实际 CLI 回执 `cli-recovered-catalog-v1.json` 返回大信、吴金锋和王文杰，并引用第 6/27/52 页。八份报告各重复三次的审计机构问题为 24/24 通过原图核对后的姓名检查；不代表全篇识别正确。

数值检索缺少主报表时，`--include-statement-pages` 可补入明确口径下的原始表格页，默认额外页上限为 16：

```powershell
.\.venv\Scripts\ragrag.exe archive-calculate `
  "金达威2019年年报，合并财务报表本期的资产总计是多少？" `
  --aliases $ragAliasPath --selection-profile report-scope-v1 `
  --verify-statement-scope --include-statement-pages `
  --output runs/my-statement-calculation.json
```

实际回执 `cli-statement-context-v1.json` 得到 4,698,547,098.55 元，引用第 68–70 页；母公司同名项目为另一个金额。同一开发批次 34 题各重复五次，基线为 151/170 严格通过、10 次错误金额、9 次拒算；口径检查为 154/170、零错误金额、16 次拒算；补入报表页后为 170/170。此为来源构造题，新增证据使成功响应 token 由约 242 万升至 522 万。较小上下文候选已完成扫参，标题适用行范围组合为训练186/186、开发169/170，剩一例选空列后拒算。完整主报表组合保留；各候选参数与有效分母见结果报告。

合同收入的分部表头需显式开启 `--contract-table-headers`。它仅放行“合同分类 | 分部… | 合计”这类原始表头；原始空列、单位和行列索引仍保留。例如海天 2020 年报 PDF 第 142 页境外主营收入减第 173 页境外合同收入，实际返回 6,053,948.45 元。两页原值为 4,112,934,207.41 和 4,106,880,258.96；计算由 Decimal 执行。显式 PDF 页码解析现在能同时读取非相邻的两个页码。

合同表头对照为 9 家公司、93 道来源构造题、各重复两次：旧规则全部拒算，新规则 186/186 严格原单元格通过。这是新增受支持表格类型的能力验证，不是自然问题正确率从 0% 升到 100%。

`numeric_evidence.py` 另修复了汇率列误继承货币单位的问题。旧入口实际把泛海 2019 年报的欧元折算汇率 `7.8155` 输出为 `7.82元`；新检查拒绝这种金额计算，`archive-ask` 可照录原值 `7.8155`。48 份报告的 469 个反例离线重放均被非货币列检查拦住，另外 2,023 个先前严格通过的计算原值、单位、币种、操作数完全不变。回执为 `numeric-validation-replay-v1.json`。空值、单位和运算检查能阻止一部分错误，仍须单独检查模型选对年份和科目。

最终自然题验收入口是 `scripts/run_final_holdout.py`：按事先记录的规则选择提示与页数，各阶段继承同一份源码。现已保留8页、baseline，并完成274题新公司检索；原模型服务余额不足，最终生成与判分尚未运行。对应自然问答命令需显式传入 `--context-pages 8 --prompt-profile baseline --no-source-context`；默认辅助表头开关未改。`scripts/continue_longrun_holdout.ps1` 校验八份固定输入，`-Execute` 时先检查服务，再继续原实验剩余阶段。

`summarize_numeric_runs.py` 把严格原单元格通过、错误金额、同值其他来源、拒算和执行失败分别汇总。上下文长度、页数和耗时分布明确有效观测数，执行失败不记成零页。更短的使用说明见 `START_HERE.md`。

`statement_scope_ranges` 将原始标题的适用范围压缩为“页 ID、起止行、合并/母公司、标题来源”，保留原行号。同页下方的新标题不会覆盖上方续表，标题或中间页未实际提供时不生成范围。实验入口 `--include-scope-ranges` 默认关闭，后续仍执行独立口径与单元格检查。

来源可读性由 `source_quality.py` 检查。`(cid:数字)` 是字体映射失败的证据；完全没有可读汉字正文的严重损坏报告会在加载阶段停止。已经定位公司但没有检索命中时，问答返回 `insufficient_evidence`，计算返回 `calculation_not_supported`，不会再要求用户重复提供已知公司年份。CID 页面恢复与原文保留检查在 `scripts/prepare_cid_ocr_overlay.py`，审计清单在 `unmapped-glyphs-v1/`。
