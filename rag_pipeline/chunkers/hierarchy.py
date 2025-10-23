from langchain_core.documents import Document
from typing import Dict, List
import uuid

def assign_chunk_ids(chunks: List[Document], granularity: str):
    for ch in chunks:
        ch.metadata["chunk_id"] = str(uuid.uuid4())[:12]
        ch.metadata["granularity"] = granularity
    return chunks


def link_hierarchy(coarse_chunks: List[Document], fine_chunks: List[Document]):
    """
    Link coarse (e.g. g0512) to fine (e.g. g0128) by parent-child relations.
    Each fine chunk is assigned to the nearest coarse chunk by parent_id match.
    """
    parent_map: Dict[str, List[str]] = {}

    # Group fine chunks under parent_id
    for f in fine_chunks:
        pid = f.metadata.get("parent_id")
        if pid:
            parent_map.setdefault(pid, []).append(f.metadata["chunk_id"])

    # Assign child_ids to parent chunks
    for p in coarse_chunks:
        pid = p.metadata.get("parent_id")
        if pid and pid in parent_map:
            p.metadata["child_ids"] = parent_map[pid]
    return coarse_chunks
