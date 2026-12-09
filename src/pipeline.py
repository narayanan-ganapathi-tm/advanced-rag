from typing import List

from langchain_groq import ChatGroq

from src.config import settings
from src.retriever import HybridRetriever


class RAGPipeline:
    def __init__(self, storage_dir: str = settings.storage_dir):
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
        self.retriever = HybridRetriever(storage_dir)
        self.llm = ChatGroq(api_key=settings.groq_api_key, model=settings.llm_model, temperature=0)

    def rewrite_query(self, question: str) -> List[str]:
        """Ask the LLM for alternative phrasings to improve recall."""
        prompt = (
            f"Generate {settings.num_query_variants} different search queries that could help answer "
            f"the question below. Return one query per line, no numbering.\n\nQuestion: {question}"
        )
        text = self.llm.invoke(prompt).content
        variants = [line.strip("-*0123456789. ").strip() for line in text.splitlines()]
        return [question] + [v for v in variants if v][: settings.num_query_variants]

    def answer(self, question: str, use_rewrite: bool = True, use_rerank: bool = True) -> dict:
        queries = self.rewrite_query(question) if use_rewrite else [question]
        candidates = self.retriever.search(queries)
        sources = (self.retriever.rerank(question, candidates) if use_rerank
                   else candidates[: settings.rerank_top_n])
        if not sources:
            return {"answer": "No relevant documents found.", "sources": [], "queries": queries}

        context = "\n\n".join(f"[{i}] ({s['source']}) {s['text']}" for i, s in enumerate(sources, 1))
        prompt = (
            "Answer the question using ONLY the context below. Cite sources like [1]. "
            "If the context does not contain the answer, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )
        return {"answer": self.llm.invoke(prompt).content, "sources": sources, "queries": queries}
