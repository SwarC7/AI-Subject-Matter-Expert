# embedding/index_faiss.py
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS


def build_faiss(docs: List[Document], embedder, out_dir: Path) -> FAISS:
    """
    Build and save a FAISS index while preserving full metadata hierarchy.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[faiss] building index with {len(docs)} docs at {out_dir}")
    vs = FAISS.from_documents(documents=docs, embedding=embedder)
    vs.save_local(str(out_dir))
    print("[faiss] index saved.")
    return vs


def load_faiss(out_dir: Path, embedder) -> FAISS:
    """
    Load an existing FAISS index with its metadata.
    """
    print(f"[faiss] loading index from {out_dir}")
    return FAISS.load_local(str(out_dir), embeddings=embedder, allow_dangerous_deserialization=True)
