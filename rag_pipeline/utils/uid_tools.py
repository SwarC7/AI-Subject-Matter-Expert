# rag_pipeline/utils/uid_tools.py
import hashlib
from langchain_core.documents import Document


def hash_text(text: str) -> str:
    """Stable UID from a text block."""
    return hashlib.sha1(text[:512].encode("utf-8", "ignore")).hexdigest()[:12]


def set_uid_metadata(doc: Document, uid: str, parent_uid=None, parent_gran=None, granularity=None):
    """Attach structural identifiers."""
    doc.metadata["uid"] = uid
    if parent_uid:
        doc.metadata["parent_uid"] = parent_uid
    if parent_gran:
        doc.metadata["parent_granularity"] = parent_gran
    if granularity:
        doc.metadata["granularity"] = granularity
    return doc
