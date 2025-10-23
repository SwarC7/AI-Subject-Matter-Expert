# chunkers/recursive.py
from __future__ import annotations
from typing import Iterable, List, Optional, Sequence, Dict, Any
from langchain_core.documents import Document

# Prefer the standalone package (LangChain >=0.2); fallback to legacy import
try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception:  # pragma: no cover
    from langchain.text_splitter import RecursiveCharacterTextSplitter  # type: ignore


# Reasonable default separators for anatomy/physiology markdown-like text
DEFAULT_SEPARATORS: Sequence[str] = (
    "\n## ",        # H2
    "\n### ",       # H3
    "\n#### ",      # H4
    "\n##### ",     # H5/H6 (rare)
    "\n\n",         # paragraph
    ". ",           # sentence-ish
    " ",            # word
    "",             # fallback to chars
)


def make_recursive_splitter(
    chunk_size: int,
    chunk_overlap: int,
    separators: Optional[Sequence[str]] = None,
    length_function=None,
) -> RecursiveCharacterTextSplitter:
    """
    Build a RecursiveCharacterTextSplitter tuned for structured textbook content.

    Args:
      chunk_size: target token/char size (paired with length_function)
      chunk_overlap: overlap between adjacent chunks
      separators: optional priority-ordered list; defaults favor headings→paragraphs
      length_function: optional callable(text)->int; e.g., tiktoken token counter

    Returns:
      A configured RecursiveCharacterTextSplitter instance.
    """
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
    Split Documents; carry metadata + record parent/child indices.

    Adds:
      - parent_id     : stable id of source doc (from metadata or hash of source)
      - chunk_index   : 0..N-1 within the parent
      - chunk_size    : length_function value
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
        # last fallback: short hash of original content
        if not parent_id:
            import hashlib
            parent_id = hashlib.sha1((d.page_content or "").encode("utf-8")).hexdigest()[:12]

        chunks = splitter.split_text(d.page_content or "")
        for i, text in enumerate(chunks):
            m = dict(meta)
            if add_parent_id:
                m[parent_key] = parent_id
                m["chunk_index"] = i
                # store approximate chunk size if splitter has length_function
                try:
                    m["chunk_size"] = splitter._length_function(text)  # noqa: SLF001
                except Exception:
                    m["chunk_size"] = len(text)
            out.append(Document(page_content=text, metadata=m))

    return out
