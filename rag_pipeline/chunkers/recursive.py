from __future__ import annotations
from typing import Iterable, List, Optional, Sequence
from langchain_core.documents import Document

# Prefer the standalone package (LangChain >=0.2); fallback to legacy import
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:  # pragma: no cover
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # fallback

from utils.tokens import get_tiktoken_len  # ✅ needed for token counting


# Default split priority: headings → paragraphs → sentences → words → chars
DEFAULT_SEPARATORS: Sequence[str] = (
    "\n## ", "\n### ", "\n#### ", "\n##### ", "\n\n", ". ", " ", ""
)


def make_recursive_splitter(
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[Sequence[str]] = None,
    length_function=None,
) -> RecursiveCharacterTextSplitter:
    """
    Build a RecursiveCharacterTextSplitter tuned for structured textbook content.
    Ensures a valid length_function is always provided.
    """
    if length_function is None:
        length_function = get_tiktoken_len()  # ✅ must be callable

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=list(separators or DEFAULT_SEPARATORS),
        length_function=length_function,
        is_separator_regex=False,
    )


def chunk_documents(
    docs: Iterable[Document],
    splitter: RecursiveCharacterTextSplitter,
    add_parent_id: bool = True,
    parent_key: str = "parent_id",
) -> List[Document]:
    """
    Split Documents and propagate metadata with parent/child tracking.

    Adds metadata:
      - parent_id   : stable id of source doc
      - chunk_index : position of chunk within parent
      - chunk_size  : token count (if length_function provided)
    """
    out: List[Document] = []

    for d in docs:
        meta = dict(d.metadata or {})
        parent_id = (
            meta.get(parent_key)
            or meta.get("source_id")
            or meta.get("source_path")
            or meta.get("filename")
        )

        # Fallback: hash of content if no parent ID
        if not parent_id:
            import hashlib
            parent_id = hashlib.sha1((d.page_content or "").encode("utf-8")).hexdigest()[:12]

        # Split content into chunks
        chunks = splitter.split_text(d.page_content or "")

        for i, text in enumerate(chunks):
            m = dict(meta)
            if add_parent_id:
                m[parent_key] = parent_id
                m["chunk_index"] = i
                try:
                    m["chunk_size"] = splitter._length_function(text)
                except Exception:
                    m["chunk_size"] = len(text)

            out.append(Document(page_content=text, metadata=m))

    return out
