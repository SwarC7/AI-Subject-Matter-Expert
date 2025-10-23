from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from utils.tokens import tiktoken_len_fn

def fixed_token_chunks(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    out = splitter.split_documents(docs)
    # annotate
    for i, d in enumerate(out):
        d.metadata["chunker"] = "fixed"
        d.metadata["chunk_size"] = chunk_size
        d.metadata["chunk_overlap"] = chunk_overlap
        d.metadata.setdefault("parent_source", d.metadata.get("source_path"))
    return out
