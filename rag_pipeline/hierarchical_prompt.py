# hierarchical_prompt.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, List

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

BASE = Path(__file__).resolve().parent
ART = BASE / "artifacts"
GRAN_TO_DIR = {
    "g0128": ART / "faiss_g0128",
    "g0512": ART / "faiss_g0512",
    "g2048": ART / "faiss_g2048",
}
LEVEL_ALIASES = {"small": "g0128", "medium": "g0512", "large": "g2048"}
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"

PARENT_MAP_PATH = ART / "parent_map.json"
CHILDREN_MAP_PATH = ART / "children_map.json"


def load_vs(granularity: str):
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return FAISS.load_local(str(GRAN_TO_DIR[granularity]), embeddings=emb, allow_dangerous_deserialization=True)


def doc_by_uid(vs: FAISS, uid: str):
    """Find exact doc by uid scanning FAISS docstore (fast enough locally)."""
    for doc in vs.docstore._dict.values():
        if doc.metadata.get("uid") == uid:
            return doc
    return None


def print_preview(prefix: str, doc) -> None:
    text = (doc.page_content or "")[:350].replace("\n", " ")
    print(f"\n{prefix} ({doc.metadata.get('uid')}):")
    print(text, "\n")


def hierarchical_retrieve():
    # load maps
    parent_map: Dict[str, Dict] = json.loads(PARENT_MAP_PATH.read_text(encoding="utf-8"))
    children_map: Dict[str, Dict] = json.loads(CHILDREN_MAP_PATH.read_text(encoding="utf-8"))

    query = input("Enter query: ").strip()
    start = input("Start from [small/medium/large]: ").strip().lower()
    start_g = LEVEL_ALIASES.get(start)
    if not start_g:
        print("Invalid start level. Choose small/medium/large.")
        return

    # initial search at chosen level
    vs = load_vs(start_g)
    seed = vs.similarity_search(query, k=1)[0]

    # breadcrumb path, remember the **exact** uids by level
    path = {"g0128": None, "g0512": None, "g2048": None}
    path[start_g] = seed.metadata["uid"]

    print_preview(f"🔹 Found best {start} chunk", seed)
    current = seed
    level = start_g

    while True:
        action = input("Zoom [in/out/stop]: ").strip().lower()
        if action == "stop":
            break

        # --- ZOOM OUT: deterministic via parent_uid ---
        if action == "out":
            cur_uid = current.metadata["uid"]
            parent_uid = parent_map.get(cur_uid, {}).get("parent_uid")
            parent_gran = parent_map.get(cur_uid, {}).get("parent_granularity")

            if not parent_uid or not parent_gran:
                print("No parent metadata found. No higher level available.")
                continue

            vs_parent = load_vs(parent_gran)
            parent_doc = doc_by_uid(vs_parent, parent_uid)
            if not parent_doc:
                print("Parent not found in index.")
                continue

            current = parent_doc
            level = parent_gran
            path[level] = parent_uid  # remember selected parent
            print_preview(f"🔸 Zoomed out to {level}", current)

        # --- ZOOM IN: structural-first; fallback to semantic among children ---
        elif action == "in":
            # decide target level
            next_level = {"g2048": "g0512", "g0512": "g0128"}.get(level)
            if not next_level:
                print("Already at smallest granularity.")
                continue

            cur_uid = current.metadata["uid"]
            # gather children structurally
            child_list: List[str] = children_map.get(cur_uid, {}).get("children", [])
            if not child_list:
                print("No child found.")
                continue

            vs_child = load_vs(next_level)

            # if we've been here before (breadcrumb), follow the same child; else choose semantically
            preferred_uid: Optional[str] = path.get(next_level)
            child_doc = None
            if preferred_uid and preferred_uid in child_list:
                child_doc = doc_by_uid(vs_child, preferred_uid)

            if not child_doc:
                # semantic fallback constrained to children only
                # Build a temporary FAISS from the subset? Easier: score all children by cosine with query embedding.
                # Shortcut: use similarity_search on the entire store and pick the top among the children.
                # (Still O(n) filter + fast enough locally)
                # Get top few from store then pick first whose uid is in child_list
                candidates = vs_child.similarity_search(query, k=min(10, len(child_list)))
                for c in candidates:
                    if c.metadata.get("uid") in child_list:
                        child_doc = c
                        break
                if not child_doc:
                    # Last resort: scan docstore and pick first child (stable order)
                    for c in vs_child.docstore._dict.values():
                        if c.metadata.get("uid") in child_list:
                            child_doc = c
                            break

            if not child_doc:
                print("Could not select a child chunk.")
                continue

            current = child_doc
            level = next_level
            path[level] = current.metadata["uid"]  # remember selection
            print_preview(f"🔸 Zoomed in to {level}", current)

        else:
            print("Type 'in', 'out', or 'stop'.")


if __name__ == "__main__":
    hierarchical_retrieve()
