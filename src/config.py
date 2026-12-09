import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    data_dir: str = os.getenv("DATA_DIR", "data")
    storage_dir: str = os.getenv("STORAGE_DIR", "storage")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    reranker_model: str = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    chunk_size: int = 800
    chunk_overlap: int = 120
    candidate_k: int = 20
    rerank_top_n: int = 5
    rrf_k: int = 60
    num_query_variants: int = 3


settings = Settings()
