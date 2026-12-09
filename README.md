# Advanced RAG Assistant

A production-style Retrieval-Augmented Generation app built on the basics from the RAG-Tutorials repo.

## Features
- **Multi-format ingestion**: PDF (per page), TXT, MD, CSV
- **Hybrid retrieval**: dense FAISS vectors + BM25 keyword search, fused with Reciprocal Rank Fusion
- **Query rewriting**: LLM generates alternative queries to improve recall
- **Cross-encoder reranking** of candidates before generation
- **Cited answers** with source file and page references
- **Streamlit UI** with document upload, index rebuild, and pipeline toggles
- **Retrieval evaluation**: Hit@k and MRR over a labelled question set

## Architecture
```
docs -> ingestion (chunk + embed) -> FAISS + chunks.json
question -> query rewrite -> [dense + BM25] -> RRF -> cross-encoder rerank -> Groq LLM -> cited answer
```

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your GROQ_API_KEY
```

## Usage
```bash
streamlit run app.py          # UI: upload docs, click "Rebuild index", ask questions
python -c "from src.ingestion import build_index; print(build_index())"   # CLI indexing
python -m src.evaluate eval_set.json                                     # retrieval metrics
pytest                                                                    # unit tests
```

## Evaluation
Add cases to `eval_set.json` as `{"question": ..., "expected": "phrase in the relevant chunk"}`. Run `python -m src.evaluate` to get `hit_rate@k` and `mrr@k`, and use these numbers to compare retrieval settings.

## Next ideas
- Agentic routing with LangGraph (decide when to retrieve, self-check answers)
- Faithfulness/answer-relevance scoring with an LLM judge
- Swap FAISS for Qdrant/Chroma for larger corpora
