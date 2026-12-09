import re
from typing import Dict, List, Sequence, Tuple


def tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Tuple[int, float]]], rrf_k: int = 60
) -> List[Tuple[int, float]]:
    """Merge ranked lists of (doc_id, score) by summing 1 / (rrf_k + rank)."""
    fused: Dict[int, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda item: item[1], reverse=True)
