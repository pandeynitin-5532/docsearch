from docsearch.hybrid.rrf import HybridRetriever, reciprocal_rank_fusion


def test_hybrid_search_deduplicates_and_preserves_channels(sample_hybrid: HybridRetriever):
    results = sample_hybrid.search("pattern matching match statement", top_k=5, version="3.12")
    ids = [r.doc_id for r in results]
    assert len(ids) == len(set(ids))
    assert results[0].doc_id == "py3_12_match"
    assert "bm25" in results[0].explanation["channels"]
    assert "vector" in results[0].explanation["channels"]


def test_rrf_boosts_documents_appearing_in_both_lists(sample_hybrid: HybridRetriever):
    bm25_hits = sample_hybrid.bm25.search("TaskGroup asyncio", top_k=5)
    q_vec = sample_hybrid.embedder.embed(["TaskGroup asyncio"])[0]
    vec_hits = sample_hybrid.vector_store.search(q_vec, "TaskGroup asyncio", top_k=5)
    fused = reciprocal_rank_fusion(bm25_hits, vec_hits, rrf_k=60, top_k=5)
    assert fused[0].doc_id == "py3_12_asyncio"
    assert fused[0].explanation["rrf_score"] > 0
