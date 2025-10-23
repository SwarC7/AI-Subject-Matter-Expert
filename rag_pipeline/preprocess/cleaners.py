# preprocess/cleaners.py
from __future__ import annotations
import re
from typing import Iterable, List, Optional, Sequence
from langchain_core.documents import Document

_DEFAULT_REMOVE_PATTERNS: Sequence[str] = (
    r"^\s*Figure\s+\d+.*$",
    r"^\s*Table\s+\d+.*$",
    r"^\s*Key\s*Terms\s*$",
    r"^\s*Chapter\s*Review\s*$",
)

def _clean_text(
    text: str,
    lowercase: bool = False,
    remove_patterns: Optional[Sequence[str]] = None,
) -> str:
    if not text:
        return ""
    lines = text.splitlines()

    # remove lines that match any pattern
    patterns = list(remove_patterns or _DEFAULT_REMOVE_PATTERNS)
    if patterns:
        rx = re.compile("|".join(f"(?:{p})" for p in patterns), flags=re.IGNORECASE)
        lines = [ln for ln in lines if not rx.match(ln)]

    # collapse multiple spaces, normalize blank lines (max 1)
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if lowercase:
        cleaned = cleaned.lower()

    return cleaned

def normalize_document(
    doc: Document,
    lowercase: bool = False,
    remove_patterns: Optional[Sequence[str]] = None,
) -> Document:
    """Return a new Document with normalized page_content; metadata preserved."""
    return Document(
        page_content=_clean_text(doc.page_content or "", lowercase=lowercase, remove_patterns=remove_patterns),
        metadata=dict(doc.metadata or {}),
    )

# --- Adapter to match your build_index.py call ---
def normalize_doc_text(
    doc: Document,
    lowercase: bool = False,
    remove_patterns: Optional[Sequence[str]] = None,
) -> Document:
    """Alias used by build_index.py; identical to normalize_document."""
    return normalize_document(doc, lowercase=lowercase, remove_patterns=remove_patterns)
