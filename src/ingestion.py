import json
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

from src.config import settings

CHUNKS_FILE = "chunks.json"
INDEX_FILE = "faiss.index"


def load_documents(data_dir: str) -> List[Document]:
    docs: List[Document] = []
    for path in sorted(Path(data_dir).rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
                    docs.append(Document(page_content=page.extract_text() or "",
                                         metadata={"source": path.name, "page": page_no}))
            elif suffix in {".txt", ".md", ".csv"}:
                docs.append(Document(page_content=path.read_text(encoding="utf-8", errors="ignore"),
                                     metadata={"source": path.name}))
        except Exception as exc:
            print(f"[WARN] Skipping {path}: {exc}")
    return docs


def build_index(data_dir: str = settings.data_dir, storage_dir: str = settings.storage_dir) -> int:
    docs = load_documents(data_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: List[Dict] = []
    for doc in splitter.split_documents(docs):
        if doc.page_content.strip():
            chunks.append({"text": doc.page_content, **doc.metadata})
    if not chunks:
        raise ValueError(f"No readable documents found in '{data_dir}'.")

    model = SentenceTransformer(settings.embedding_model)
    embeddings = model.encode([c["text"] for c in chunks], normalize_embeddings=True,
                              show_progress_bar=True).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.ascontiguousarray(embeddings))

    out = Path(storage_dir)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / INDEX_FILE))
    (out / CHUNKS_FILE).write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    return len(chunks)
