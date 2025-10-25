# hierarchical_prompt.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, List

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBED_MODELS, model_index_dirs  # <- uses your new config

LEVEL_ALIASES = {"small": "g0128", "medium": "g0512", "large": "g2048"}

def _choose_model_key() -> str:
    print("Available embedding models:")
    for k, v in EMBED_MODELS.items():
        print(f" - {k:6s} : {v}")
    mk = input("Model key to use [default: mpnet]: ").strip().lower() or "mpnet"
    if mk not in EMBED_MODELS:
        print(f"Unknown model key '{mk}'. Falling back to 'mpnet'.")
        mk = "mpnet"
    return mk

def load_vs(index_dir: Path, model_name: str):
    emb = HuggingFaceEmbeddings(model_name=model_name)
    return FAISS.load_local(
        folder_path=str(index_dir),
        embeddings=emb,
        allow_dangerous_deserialization=True,
    )

def doc_by_uid(vs: FAISS, uid: str):
    """Find exact doc by uid scanning FAISS docstore (fast enough locally)."""
    for doc in vs.docstore._dict.values():
        if doc.metadata.get("uid") == uid:
            return doc
    return None

def print_preview(prefix: str, doc) -> None:
    text = (doc.page_content or "").replace("\n", " ")[:350]
    print(f"\n{prefix} ({doc.metadata.get('uid')}):")
    print(text, "\n")

def hierarchical_retrieve():
    # --- choose model & resolve paths ---
    model_key = _choose_model_key()
    model_name = EMBED_MODELS[model_key]
    paths = model_index_dirs(model_key)

    # check required files
    for g in ["g0128", "g0512", "g2048"]:
        if not (paths[g] / "index.faiss").exists():
            print(f"Missing FAISS index for {g} at {paths[g]}. Build indexes first.")
            return
    if not paths["parent_map"].exists() or not paths["children_map"].exists():
        print("Missing hierarchy maps (parent_map.json / children_map.json). Rebuild indexes to regenerate them.")
        return

    # load maps
    parent_map: Dict[str, Dict] = json.loads(paths["parent_map"].read_text(encoding="utf-8"))
    children_map: Dict[str, Dict] = json.loads(paths["children_map"].read_text(encoding="utf-8"))

    # --- interactive session ---
    query = input("Enter query: ").strip()
    start = input("Start from [small/medium/large]: ").strip().lower()
    start_g = LEVEL_ALIASES.get(start)
    if not start_g:
        print("Invalid start level. Choose small/medium/large.")
        return

    # initial search at chosen level
    vs = load_vs(paths[start_g], model_name)
    seed_hits = vs.similarity_search(query, k=1)
    if not seed_hits:
        print("No results at the starting level.")
        return
    seed = seed_hits[0]

    # breadcrumb path, remember the **exact** uids by level
    path = {"g0128": None, "g0512": None, "g2048": None}
    path[start_g] = seed.metadata["uid"]

    print(f"\nUsing model: {model_key} -> {model_name}")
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
            par_info = parent_map.get(cur_uid, {})
            parent_uid = par_info.get("parent_uid")
            parent_gran = par_info.get("parent_granularity")

            if not parent_uid or not parent_gran:
                print("No parent metadata found. No higher level available.")
                continue

            vs_parent = load_vs(paths[parent_gran], model_name)
            parent_doc = doc_by_uid(vs_parent, parent_uid)
            if not parent_doc:
                print("Parent not found in index.")
                continue

            current = parent_doc
            level = parent_gran
            path[level] = parent_uid  # remember selected parent
            print_preview(f"🔸 Zoomed out to {level}", current)

        # --- ZOOM IN: structural-first; semantic fallback among children ---
        elif action == "in":
            next_level = {"g2048": "g0512", "g0512": "g0128"}.get(level)
            if not next_level:
                print("Already at smallest granularity.")
                continue

            cur_uid = current.metadata["uid"]
            child_list: List[str] = children_map.get(cur_uid, {}).get("children", [])
            if not child_list:
                print("No child found.")
                continue

            vs_child = load_vs(paths[next_level], model_name)

            # If we've been here before (breadcrumb), follow the same child; else choose semantically
            preferred_uid: Optional[str] = path.get(next_level)
            child_doc = None
            if preferred_uid and preferred_uid in child_list:
                child_doc = doc_by_uid(vs_child, preferred_uid)

            if not child_doc:
                # semantic selection constrained to known children
                candidates = vs_child.similarity_search(query, k=min(20, max(5, len(child_list))))
                for c in candidates:
                    if c.metadata.get("uid") in child_list:
                        child_doc = c
                        break
                if not child_doc:
                    # Last resort: first available child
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
