# build_index.py
from __future__ import annotations

import sys
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict

from langchain_core.documents import Document

from config import (
    EXPORTS_DIR,
    FORMAT_DIRS,
    ARTIFACTS_DIR,
    INDEX_DIRS,
    EMBED_MODELS,
    EMBED_MODEL_KEY,
    LOWERCASE,
    REMOVE_LINES_REGEXES,
)

from loaders.file_loaders import load_all_documents_from_exports
from preprocess.cleaners import normalize_doc_text
from preprocess.dedupe import dedupe_documents
from chunkers.recursive import make_recursive_splitter
from embedding.embedder import get_embedder
from embedding.index_faiss import build_faiss


def hash_text(text: str) -> str:
    return hashlib.sha1(text[:512].encode("utf-8", "ignore")).hexdigest()[:12]


def _load_all() -> List[Document]:
    docs = load_all_documents_from_exports(EXPORTS_DIR, FORMAT_DIRS)
    print(f"[load] documents: {len(docs)}")
    return docs


def _clean(docs: List[Document]) -> List[Document]:
    cleaned = [normalize_doc_text(d, lowercase=LOWERCASE, remove_patterns=REMOVE_LINES_REGEXES) for d in docs]
    cleaned = [d for d in cleaned if (d.page_content or "").strip()]
    print(f"[clean] after normalize: {len(cleaned)}")
    return cleaned


def _dedupe(docs: List[Document]) -> List[Document]:
    kept, stats = dedupe_documents(docs)
    print(f"[dedupe] kept={stats['kept']} dropped={stats['dropped']} short_skipped={stats.get('short_skipped',0)}")
    return kept


def make_hierarchical_chunks(docs: List[Document]) -> Dict[str, List[Document]]:
    """
    Build true parent→child structure:
      g2048 (large) → g0512 (medium) → g0128 (small)
    Each chunk gets:
      - uid
      - parent_uid (+ parent_granularity)
      - granularity
    """
    print("[chunk] building hierarchical chunks...")
    hierarchy = {"g2048": [], "g0512": [], "g0128": []}

    splitters = {
        "g2048": make_recursive_splitter(chunk_size=2048, chunk_overlap=256),
        "g0512": make_recursive_splitter(chunk_size=512,  chunk_overlap=64),
        "g0128": make_recursive_splitter(chunk_size=128,  chunk_overlap=16),
    }

    for doc in docs:
        coarse_chunks = splitters["g2048"].split_documents([doc])
        for cc in coarse_chunks:
            cc.metadata["uid"] = hash_text(cc.page_content)
            cc.metadata["granularity"] = "g2048"

            medium_chunks = splitters["g0512"].split_documents([cc])
            for mc in medium_chunks:
                mc.metadata["uid"] = hash_text(mc.page_content)
                mc.metadata["parent_uid"] = cc.metadata["uid"]
                mc.metadata["parent_granularity"] = "g2048"
                mc.metadata["granularity"] = "g0512"

                fine_chunks = splitters["g0128"].split_documents([mc])
                for fc in fine_chunks:
                    fc.metadata["uid"] = hash_text(fc.page_content)
                    fc.metadata["parent_uid"] = mc.metadata["uid"]
                    fc.metadata["parent_granularity"] = "g0512"
                    fc.metadata["granularity"] = "g0128"
                    hierarchy["g0128"].append(fc)

                hierarchy["g0512"].append(mc)
            hierarchy["g2048"].append(cc)

    print(f"[chunk] created: 2048={len(hierarchy['g2048'])}, 512={len(hierarchy['g0512'])}, 128={len(hierarchy['g0128'])}")
    return hierarchy


def _embed_and_index(granularity: str, chunks: List[Document]) -> None:
    out_dir = INDEX_DIRS[granularity]
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = EMBED_MODELS[EMBED_MODEL_KEY]
    print(f"[embed] model: {model_name}")
    embedder = get_embedder(model_name)

    print(f"[index] building FAISS → {out_dir}")
    build_faiss(chunks, embedder, out_dir)
    print("[index] done.")


def _save_hierarchy_map(hierarchy: Dict[str, List[Document]]) -> None:
    """
    Persist compact maps so the prompt tool can do structural zoom
    without re-searching:
      - parent_map: uid -> {"granularity":..., "parent_uid":..., "parent_granularity":...}
      - children_map: uid -> {"granularity":..., "children":[child_uid,...]}
    """
    parent_map: Dict[str, Dict] = {}
    children_map: Dict[str, Dict] = defaultdict(lambda: {"granularity": None, "children": []})

    # Fill parent links
    for g in ["g2048", "g0512", "g0128"]:
        for d in hierarchy[g]:
            uid = d.metadata["uid"]
            gran = d.metadata["granularity"]
            parent_uid = d.metadata.get("parent_uid")
            parent_gran = d.metadata.get("parent_granularity")

            parent_map[uid] = {
                "granularity": gran,
                "parent_uid": parent_uid,
                "parent_granularity": parent_gran,
            }

    # Fill children links (reverse index)
    for g in ["g0512", "g0128"]:
        for d in hierarchy[g]:
            uid = d.metadata["uid"]
            parent_uid = d.metadata.get("parent_uid")
            gran = d.metadata["granularity"]
            # ensure entry for this node
            if uid not in children_map:
                children_map[uid] = {"granularity": gran, "children": []}
            # add into parent's children list
            if parent_uid:
                if parent_uid not in children_map:
                    # we might not have visited parent yet; set gran later or now
                    parent_gran = d.metadata.get("parent_granularity", "g2048" if gran=="g0512" else "g0512")
                    children_map[parent_uid] = {"granularity": parent_gran, "children": []}
                children_map[parent_uid]["children"].append(uid)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "parent_map.json").write_text(json.dumps(parent_map, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "children_map.json").write_text(json.dumps(children_map, indent=2), encoding="utf-8")
    print(f"[hierarchy] saved maps → {ARTIFACTS_DIR / 'parent_map.json'} , {ARTIFACTS_DIR / 'children_map.json'}")


def main():
    docs = _load_all()
    if not docs:
        print("No documents found. Check EXPORTS_DIR/FORMAT_DIRS in config.py", file=sys.stderr)
        sys.exit(1)

    docs = _clean(docs)
    docs = _dedupe(docs)
    by_type = Counter(d.metadata.get("doc_type", "?") for d in docs)
    print(f"[stats] by doc_type: {dict(by_type)}")

    hierarchy = make_hierarchical_chunks(docs)

    # Save maps FIRST (independent of FAISS)
    _save_hierarchy_map(hierarchy)

    # Build per-granularity FAISS stores
    for g, chunks in hierarchy.items():
        if not chunks:
            print(f"[warn] no chunks for {g}, skipping index")
            continue
        _embed_and_index(g, chunks)


if __name__ == "__main__":
    main()
