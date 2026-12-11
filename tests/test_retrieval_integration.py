from haystack import Document
from haystack_integrations.components.retrievers.qdrant import QdrantEmbeddingRetriever
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from ragrag.retrieval import ChineseBM25Retriever


def test_chinese_keyword_retrieval_and_scope_reject_other_report():
    documents = [
        Document(id="allowed", content="公司制定采购管理办法", meta={"report_id": "a"}),
        Document(id="outside", content="采购采购采购管理办法", meta={"report_id": "b"}),
    ]
    retriever = ChineseBM25Retriever(documents, top_k=2)
    assert {doc.id for doc in retriever.run(query="采购管理")["documents"]} == {"allowed", "outside"}
    scoped = retriever.run(query="采购管理", report_id="a")["documents"]
    assert [doc.id for doc in scoped] == ["allowed"]


def test_real_local_qdrant_persists_and_filters_equal_vectors(tmp_path):
    store = QdrantDocumentStore(path=str(tmp_path / "qdrant"), index="test", embedding_dim=3,
                               progress_bar=False)
    docs = [
        Document(id="allowed", content="甲公司的公开资料", embedding=[1.0, 0.0, 0.0],
                 meta={"report_id": "a", "page_id": "a:1"}),
        Document(id="outside", content="乙公司的公开资料", embedding=[1.0, 0.0, 0.0],
                 meta={"report_id": "b", "page_id": "b:1"}),
    ]
    store.write_documents(docs)
    store.close()
    reopened = QdrantDocumentStore(path=str(tmp_path / "qdrant"), index="test", embedding_dim=3,
                                  progress_bar=False)
    try:
        assert reopened.count_documents() == 2
        result = QdrantEmbeddingRetriever(document_store=reopened).run(
            query_embedding=[1.0, 0.0, 0.0],
            filters={"field": "meta.report_id", "operator": "==", "value": "a"},
        )
        assert [doc.id for doc in result["documents"]] == ["allowed"]
    finally:
        reopened.close()
