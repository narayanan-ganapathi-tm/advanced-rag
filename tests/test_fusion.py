from src.fusion import reciprocal_rank_fusion, tokenize


def test_tokenize_lowercases_and_splits_words():
    assert tokenize("What is Attention-Mechanism?") == ["what", "is", "attention", "mechanism"]


def test_rrf_prefers_docs_ranked_high_in_multiple_lists():
    dense = [(1, 0.9), (2, 0.8), (3, 0.7)]
    sparse = [(3, 5.0), (1, 4.0)]
    fused = reciprocal_rank_fusion([dense, sparse], rrf_k=60)
    assert [doc_id for doc_id, _ in fused][0] == 1


def test_rrf_handles_empty_rankings():
    assert reciprocal_rank_fusion([[], []]) == []
