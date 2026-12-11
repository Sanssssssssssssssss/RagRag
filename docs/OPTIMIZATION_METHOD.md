# RAG 参数研究方法

这轮把参数选择做成可复现实验：**召回结果缓存 → 随机搜索 / TPE → 小规模重排网格 → 开发集冻结 → 新公司测试**。服务继续使用 Haystack、Qdrant、BM25S 和 DeepSeek v4.1 Flash；Optuna 4.9.0 只用于实验。

## 方法依据与取舍

| 方法 | 本项目怎么用 | 边界 |
|---|---|---|
| 随机搜索 | 固定种子，128 次，覆盖权重与离散参数 | 是搜索基准，不保证全局最优 |
| TPE | 相同空间、相同 128 次预算；前 24 次随机探索 | 单种子比较，不能证明算法普遍优越 |
| 分阶段搜索 | 第一阶段不调用重排，为每种改写模式提名一种召回配置；第二阶段加入原方案做重排网格 | 候选提名可能遗漏重排后表现好的组合 |
| 多目标筛选 | 保留 Recall、NDCG、改写调用数、重排页数的 Pareto 集 | 调用数是成本代理，真实耗时另测 |
| 公司隔离 | 训练 12 家、开发 5 家、新测试 7 家；选参按公司平均 | 训练与开发数据来自上一轮，已重复使用 |
| 配对 bootstrap | 对相同问题按公司重采样 5,000 次 | 仅 7 家测试公司，区间可能很宽 |

随机搜索的依据是 Bergstra 与 Bengio 的[原始论文](https://jmlr.org/papers/v13/bergstra12a.html)。TPE 的实现与多目标用法参考 [Optuna 官方说明](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)及[多目标示例](https://optuna.readthedocs.io/en/stable/tutorial/20_recipes/002_multi_objective.html)。这些方法适合做本项目的搜索工具，效果仍需本地实验验证。

独立测试与公司隔离参考 [scikit-learn 分组交叉验证说明](https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators-for-grouped-data)和[模型选择过拟合研究](https://jmlr.org/papers/v11/cawley10a.html)。本轮实现的是公司隔离的 train/dev/test 和公司宏平均，**没有运行嵌套交叉验证**。

RAG 多环节组合与效率取舍可参见 [Searching for Best Practices in Retrieval-Augmented Generation](https://arxiv.org/abs/2407.01219)。检索命中与回答正确需要分别评价；[RAGChecker](https://arxiv.org/abs/2408.08067)也是按模块诊断的参考。本轮没有安装或运行 RAGChecker，继续保留页标注指标及单独的回答回执。

## 本轮实际搜索空间

| 参数 | 取值 |
|---|---|
| 查询改写 | 关闭 / 开启两条等价查询 |
| 三路权重 | 向量块、结构块、页面分别从 0.05–0.85 采样，再归一化 |
| 每路召回深度 | 40 / 80 |
| 三路 RRF 平滑参数 | 5 / 15 / 30 / 60 / 90 |
| 查询间 RRF 平滑参数 | 10 / 30 / 60 |
| 原问题权重 | 1 / 2 / 4；每条改写权重为 1 |
| 最终候选池，第二阶段 | 24 / 48 / 80 页 |
| 原召回排名占比，第二阶段 | 0.3 / 0.5 / 0.7 / 0.9 / 1.0 |

第一阶段固定 48 页候选，不重排，共 256 次。第二阶段最多三种召回配置 × 三种池大小 × 五种混合权重，共 45 组。混合权重 1.0 表示直接使用召回顺序，实际服务跳过重排请求。

两种优化器使用相同随机种子，前 24 次初始化相同，因此 256 次试验对应 232 组不同参数。`search-curves.csv` 保留每次结果与累计最优值，可以查看是否已进入平台期。

训练目标为公司宏平均 Recall@8，NDCG@10 用极小权重打破近似平局。训练后各改写模式只留一组，连同原方案共三组进入开发集。开发集按宏平均 Recall@8、NDCG@10、MRR 依次选择质量优胜者；如果某组距其 Recall 不超过 1 个百分点、NDCG 不超过 0.015，优先选少改写调用、少重排页的配置。该规则在实验开始时写入承诺文件。

停止条件是固定试验预算，不因测试结果不好而追加搜索。全部候选使用完整 86 道训练题，没有按题目难度挑子集，也没有提前裁剪 trial。本规模下缓存回放便宜，先保留全部公司更容易解释；以后扩大清洗或切块搜索时，再评估 [Optuna 的 successive halving / Hyperband](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html)。

## 缓存和真实性

- 向量、查询计划和重排分数沿用本地内容缓存；三路原始召回另存压缩特征文件。
- 离线排名回放与线上融合共享相同截断位置、去重方式和并列规则，有包含重复页的等价性测试。
- 每种候选池都重新融合后计算对应重排输入，不能简单截断最大池的最终排名。
- BM25S 使用官方 `save/load(mmap=True)`，缓存身份包含有序文档内容、ID、分词代码、库版本、k1、b。参考 [BM25S 文档](https://bm25s.github.io/)。
- 缓存命中后的耗时不当成冷请求耗时。真实请求单独记录初始化、检索、回答时间和缓存条件。

## 代码入口

1. `scripts/prepare_search_dataset.py`：原训练/开发数据与全新测试公司组合；筛选只依据结构、来源匹配、页码可用性。
2. `src/ragrag/advanced.py`：`recall_branches()` 输出三路原始候选；`fuse_candidates()` 应用配置。
3. `src/ragrag/optimization.py`：轻量排名回放、公司宏平均、Pareto、配对区间。
4. `scripts/search_retrieval.py`：研究流程、固定预算、数据/源码/模型校验、单次测试。
5. `src/ragrag/retrieval.py`：BM25 持久化缓存。

复现时使用新运行名，避免覆盖已有回执：

```powershell
.\.venv\Scripts\python.exe scripts/search_retrieval.py tune --name round05-reproduce
.\.venv\Scripts\python.exe scripts/search_retrieval.py holdout --name round05-reproduce
```

新运行名只隔离输出，不会让已看过的测试公司重新变成盲测。后续选择新参数，需要新测试数据，或者明确把本轮测试降为回归集。

## 后续研究顺序

先依据本轮失败页定位问题，再分轮研究：表头/单位继承、章节边界与长表汇总；随后才扫切块长度、重叠、BM25 k1/b。每轮固定其他环节，记录相同输入下的增量和退步。OCR、权限和大规模并发需要各自的数据与验收，当前年报 TXT 实验不能覆盖。
