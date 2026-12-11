复用同一个 `ArchiveQA` 实例，并让报告缓存容纳常用报告集合，可以明显降低报告反复加载的开销。每次问题都新建实例时，这项收益不存在。

本机测试固定 32 份报告、4 种容量、2 个独立进程轮次，每个进程 320 次查询，合计 2,560 次。每次最多驻留指定数量的报告；全部零错误，所有相同问题的排序哈希一致。第二轮逆序运行容量，保留磁盘及操作系统缓存。

| 第二轮容量 | 采样峰值 RSS | 轮转查询 4 份报告 P50 | 轮转查询 12 份报告 P50 | 混合查询 P50 |
|---:|---:|---:|---:|---:|
| 2 | 345.6 MiB | 0.577 s | 0.447 s | 0.522 s |
| 4 | 375.8 MiB | 0.016 s | 0.550 s | 0.017 s |
| 8 | 414.8 MiB | 0.013 s | 0.432 s | 0.015 s |
| 16 | 495.4 MiB | 0.013 s | 0.013 s | 0.014 s |

容量 4 适合该测试的四份热报告集合，容量 16 才能容纳十二份报告的轮转集合。容量增加并不会普遍加速；不断查询不同报告时仍需要加载。这组关闭远程重排和生成，不能当作完整问答响应时间或多用户吞吐量。

首次容量 2 进程同时预热部分磁盘索引，不能拿它与后续进程直接计算容量收益。回执保留两轮全部结果：`runs/longrun-20261021/cache-capacity-v1/summary.json`。

```python
from pathlib import Path
from ragrag.archive_qa import ArchiveQA

aliases = Path("runs/longrun-20261021/archive-aliases-v6/aliases.json")
with ArchiveQA(aliases_path=aliases, max_loaded_reports=4, edge_policy="facts") as qa:
    for question in questions:
        result = qa.ask(question, capture_evidence=True)
        save_result(result)
```

`ArchiveRetriever._load` 使用有上限的 LRU；报告退出缓存时关闭相应资源。磁盘 BM25 索引以内容哈希命名，完整写入临时目录后发布，允许其他进程读取相同的不可变索引。

实例内部的报告缓存和 `last_trace` 是可变状态。此测试使用顺序请求；并发服务应让每个工作进程持有自己的实例，或串行保护实例访问，不能由这个结果推断共享实例的线程安全性。现有默认容量仍为 2，部署时按实际工作集合和内存预算选择。
