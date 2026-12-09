import json
from pathlib import Path
from typing import Dict, List, Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import settings
from src.fusion import reciprocal_rank_fusion, tokenize
from src.ingestion import CHUNKS_FILE, INDEX_FILE


class HybridRetriever:
    """Dense (FAISS) + sparse (BM25) retrieval fused with RRF, then cross-encoder reranking."""

    def __init__(self, storage_dir: str = settings.storage_dir):
        base = Path(storage_dir)
        self.chunks: List[Dict] = json.loads((base / CHUNKS_FILE).read_text(encoding="utf-8"))
        self.index = faiss.read_index(str(base / INDEX_FILE))
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.embedder = SentenceTransformer(settings.embedding_model)
        self._reranker: Optional[CrossEncoder] = None

    @property
    def reranker(self) -> CrossEncoder:
        if self._reranker is None:
            self._reranker = CrossEncoder(settings.reranker_model)
        return self._reranker

    def _dense(self, query: str, k: int) -> List[tuple]:
        emb = self.embedder.encode([query], normalize_embeddings=True).astype("float32")
        scores, ids = self.index.search(emb, k)
        return [(int(i), float(s)) for s, i in zip(scores[0], ids[0]) if i != -1]

    def _sparse(self, query: str, k: int) -> List[tuple]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top if scores[i] > 0]

    def search(self, queries: List[str], k: int = settings.candidate_k) -> List[Dict]:
        """Run hybrid retrieval for every query variant and fuse all rankings."""
        rankings = []
        for q in queries:
            rankings.append(self._dense(q, k))
            rankings.append(self._sparse(q, k))
        fused = reciprocal_rank_fusion(rankings, settings.rrf_k)[:k]
        return [{**self.chunks[doc_id], "id": doc_id, "rrf_score": score} for doc_id, score in fused]

    def rerank(self, query: str, candidates: List[Dict], top_n: int = settings.rerank_top_n) -> List[Dict]:
        if not candidates:
            return []
        pairs = [(query, c["text"]) for c in candidates]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
        return [{**c, "rerank_score": float(s)} for c, s in ranked[:top_n]]
