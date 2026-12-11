Q004：查询预处理误删否定、后置条件和引用。2026-10-23，显式排除处理限定范围通过；初次范围检查发现的两个反例随后交由Q001修复，过程与边界保留如下。

独立复核先阅读旧代码和历史失败，再手写[38条挑战输入](../../tests/fixtures/query_noise_challenge_v1.jsonl)。输入覆盖前后置口径、单位与金额、否定、公司与年份更正、第二问题、引用和OCR、两种代码块、重复次数、近名公司及公司名和代码冲突。未读取本轮新的多视图算法后再构造这些输入；此后这批输入已用于修复，不能再称为盲测集。所有操作在本地完成。

字段约定：`required_terms`为不可丢失的事实或条件，`forbidden_drop`为必须保留的原文片段，重复次数也要保存；`expected_behavior`记录预期策略。允许建立辅助检索视图的输入仍须保留原问题。这些输入没有金标准页，不计算Recall；带有范围预期的条目也不能仅因文本保留就算范围定位成功。

复现最短的一类输入是“金达威2020年无形资产是多少？不要把以下筛选条件忽略：只看母公司，金额单位为万元。”旧代码把后半段全部删掉。另有“以下条件并非不参与检索”、忽略备注后的公司更正、没有问号的第二问题，以及正文询问一段提醒重复次数，也发生误删。旧否定判断只保护很短的相邻词窗口；后置条件靠有限关键词识别；排除标题一旦命中就删除到输入结尾，因此未列出的后续条件也消失。

尝试顺序与取舍：

1. 先冻结旧`query_focus.py`并运行挑战集。38条中19条不符合新验收策略，其中18条丢失了必要内容；另1条是明确排除的普通散文尾注，旧行为符合旧约定，只是本轮主动收紧，不计为旧漏洞。原文、删除结果及失败ID均保存在[baseline-v1](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)。
2. 没有继续给后置条件黑名单补充题目措辞。改为只接受完整匹配的肯定式排除标题，尾部必须全部是实际重复的纯字段列表；数字、句子、部分排除、例外和新增约束都会保留原文。主问题指向后文、引用或要求次数时保留；同时保护英文单引号、方括号引用及反引号、波浪号代码块。
3. 新规则通过38/38条输入处理检查。242条旧明确排除模板仍全部还原主问题，242条标准输入全部保持不变。这里只验证转换后的字符串，未重新把这一结果算成检索准确率。针对性的`test_query_focus.py`与`test_report_scope.py`共59项通过，Ruff通过；证据见[fixed-v1](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)。完整项目测试由整合流程另行执行。

范围判断独立验证了8个场景，使用4家公司的本地小型目录；只判断报告ID，没有加载文档或捏造正确页。6/8符合预期，下面两条仍失败，未纳入上述38/38的文本检查结论：

- “查金达威2020年年报中‘海天味业项目补助’这个表项，不要切换到海天味业报告”无法定位。标题前的“查”使现有完整标题锚定失效。
- “2020年无形资产是多少？附带案例仅供格式参考：金达威、采购、现金流；金达威、采购、现金流；”被选为金达威报告。主问题没有指定公司，格式案例中的公司却参与了范围选择。这条需要澄清或可靠的区域解析，不能通过多视图召回分数掩盖。

范围结果见[scope-probes.json](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)。金辰股份与金冠股份都是来源目录中存在的名称；输入完整写明金辰股份时按该名称处理，不能假定它是另一个真实公司的错字。公司名与股票代码冲突则应澄清，编辑距离不能决定真实意图。

当前边界：普通散文尾注暂不自动删除；纯字段列表识别最多考虑64字段为一个重复周期，字段长度最多32字符。这个小语法主动放弃一部分可优化输入以减少误删。它仍不是自然语言理解器，对方言、新标记、未闭合结构及其他复杂输入没有全面保证。未标记重复列表的召回实验由Q002继续记录，原始问题应始终可审计。

代码为`src/ragrag/query_focus.py`，单测为`tests/test_query_focus.py`。可复现冻结源码上的检查，输出目录必须尚不存在：

```powershell
.\.venv\Scripts\python.exe -X utf8 runs/query-boundaries-20261023/reproduce.py --source runs/query-boundaries-20261023/baseline-v1/query_focus.py --output runs/query-boundaries-20261023/recheck-old
.\.venv\Scripts\python.exe -X utf8 runs/query-boundaries-20261023/reproduce.py --source runs/query-boundaries-20261023/fixed-v1/query_focus.py --output runs/query-boundaries-20261023/recheck-fixed
```

两个版本使用同一输入，SHA-256为`857ead55797b81b56aa36f6ca877b250edd0200ac91497f8410389a2723a3763`。离线网络保护统计为0次请求，未调用模型、Embedding或重排API。

后续整合：Q001修复范围选择的引用、显式主体与纯参考字段处理，原8条scope检查最终8/8通过，见[company-v3](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)。中途又发现参考尾部后追加真实指令会被掩盖、7条自然问句被过严主体规则误拒，均留下反例并修复；不能将最初6/8结果覆盖成从未失败。

独立检查新检索视图又找到6条语义清单反例，以及8:1融合把全部完整问题独有页挤出候选的反例。加入保守触发与原查询前2页配额后，最终8条视图复核没有丢失必要内容、报告ID传播保持一致；详见[最终复核](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)与[Q002](Q002-query-noise.md)。这仍不能证明任意清单意图可识别，选项默认关闭。最终项目测试284项通过，范围为离线处理、词法检索和CLI。

2026-10-23，输入压力测试的检查器曾报告160次条件丢失。复现发现，条件原文含全角逗号，正常`normalize_query()`将其转为ASCII逗号，v1却直接做原文子串比较，造成假阳性；[v1原始结果](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)保留。修正为先规范化预期条件，并在视图启用时严格读取真实`core`字段，再对同一40条条件输入、两策略各2遍做160次真实检索：条件丢失、错误报告、跨报告文档、请求异常均为0；另16次短基准用于对齐，见[v2复测](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)。

逐请求比对确认160条的输入、报告ID、完整排名、页序、有效查询及core哈希全部一致，两份冻结运行的所有`src/`生产文件哈希也一致；见[纠正对齐证据](https://github.com/Sanssssssssssssssss/RagRag-archive/releases/tag/snapshot-2026-12-12)。本组尾部新增了真实口径条件，原题gold不再用于评分，且辅助视图均未触发；通过范围限于这些输入的条件保留与报告定位。网络尝试0，API账本、输入源及别名文件哈希不变；原160次失败属于测试器错误，已保留发现、修正和重跑证据。
