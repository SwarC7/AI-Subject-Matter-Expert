from pathlib import Path
from typing import List
from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore

def build_faiss(docs: List[Document], embedder, out_dir: Path) -> FAISS:
    out_dir.mkdir(parents=True, exist_ok=True)
    vs = FAISS.from_documents(documents=docs, embedding=embedder)
    vs.save_local(str(out_dir))
    return vs

def load_faiss(out_dir: Path, embedder) -> FAISS:
    return FAISS.load_local(str(out_dir), embeddings=embedder, allow_dangerous_deserialization=True)
