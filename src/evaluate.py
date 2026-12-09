"""Retrieval evaluation: Hit@k and MRR over a labelled question set.

eval_set.json format:
[{"question": "...", "expected": "a phrase that must appear in the relevant chunk"}]
"""
import json
import sys
from pathlib import Path

from src.retriever import HybridRetriever


def evaluate(eval_path: str = "eval_set.json", k: int = 5) -> dict:
    retriever = HybridRetriever()
    cases = json.loads(Path(eval_path).read_text(encoding="utf-8"))
    hits, reciprocal_ranks = 0, []
    for case in cases:
        candidates = retriever.search([case["question"]])
        ranked = retriever.rerank(case["question"], candidates, top_n=k)
        rank = next((i for i, c in enumerate(ranked, 1) if case["expected"].lower() in c["text"].lower()), None)
        if rank:
            hits += 1
            reciprocal_ranks.append(1.0 / rank)
        else:
            reciprocal_ranks.append(0.0)
    n = len(cases)
    return {"hit_rate@k": hits / n, "mrr@k": sum(reciprocal_ranks) / n, "k": k, "num_cases": n}


if __name__ == "__main__":
    print(json.dumps(evaluate(sys.argv[1] if len(sys.argv) > 1 else "eval_set.json"), indent=2))
