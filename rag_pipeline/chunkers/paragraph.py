from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import CharacterTextSplitter

def paragraph_chunks(docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    # paragraph-aware via double-newline
    splitter = CharacterTextSplitter(
        separator="\n\n", chunk_size=chunk_size, chunk_overlap=chunk_overlap, is_separator_regex=False
    )
    out = splitter.split_documents(docs)
    for d in out:
        d.metadata["chunker"] = "paragraph"
        d.metadata["chunk_size"] = chunk_size
        d.metadata["chunk_overlap"] = chunk_overlap
    return out
