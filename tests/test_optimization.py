from dataclasses import replace

import pytest
from haystack import Document

from ragrag.advanced import fuse_candidates
from ragrag.optimization import BASELINE, replay_pages, summarize
from ragrag.retrieval import ChineseBM25Retriever


@pytest.mark.parametrize("rewrite", [False, True])
@pytest.mark.parametrize("depth,pool,k", [(2, 2, 5), (5, 3, 60)])
def test_replay_matches_serving_with_duplicate_pages_and_ties(rewrite, depth, pool, k):
    parents = {key: Document(id=key, content=key, meta={"page_id": key}) for key in "abcd"}
    raw = [[["a", "a", "b", "c"], ["c", "b", "d"], ["d", "a", "b"]],
           [["c", "a", "b"], ["b", "c"], ["d", "b", "a"]]]
    docs = [[[Document(id=f"{p}-{j}", content=p, meta={"page_id": p})
              for j, p in enumerate(branch)] for branch in variant] for variant in raw]
    candidate = {**BASELINE, "rewrite": rewrite, "branch_depth": depth, "pool_size": pool, "rrf_k": k}
    assert replay_pages(raw, candidate) == [doc.id for doc in fuse_candidates(docs, parents, candidate)]


def test_company_macro_does_not_let_a_large_company_dominate():
    def metric(x):
        return {k: x for k in ("recall@8", "recall@10", "ndcg@10", "mrr")}
    rows = [{"stock_code": "a", "metrics": metric(1.)}] * 9 + [{"stock_code": "b", "metrics": metric(0.)}]
    result = summarize(rows)
    assert result["recall@8"] == .9
    assert result["macro_recall@8"] == .5


def test_bm25_cache_preserves_ranking_and_invalidates_content_and_parameters(tmp_path):
    docs = [Document(id="a", content="采购管理制度", meta={"report_id": "a"}),
            Document(id="b", content="采购合同管理规范", meta={"report_id": "b"})]
    first = ChineseBM25Retriever(docs, cache_dir=tmp_path, top_k=2)
    loaded = ChineseBM25Retriever(docs, cache_dir=tmp_path, top_k=2)
    assert not first.cache_hit and loaded.cache_hit
    for scope in ("", "a"):
        a = first.run("采购管理", report_id=scope)["documents"]
        b = loaded.run("采购管理", report_id=scope)["documents"]
        assert [(d.id, d.score) for d in a] == [(d.id, d.score) for d in b]
    assert not ChineseBM25Retriever(docs, b=.2, cache_dir=tmp_path).cache_hit
    changed = [replace(docs[0], content="营业收入"), docs[1]]
    assert not ChineseBM25Retriever(changed, cache_dir=tmp_path).cache_hit
    assert not ChineseBM25Retriever(docs[::-1], cache_dir=tmp_path).cache_hit
