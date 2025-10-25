# build_index.py
from __future__ import annotations

import sys
import json
import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Dict

from langchain_core.documents import Document

from config import (
    EXPORTS_DIR,
    FORMAT_DIRS,
    ARTIFACTS_DIR,   # base artifacts folder
    EMBED_MODELS,    # {"mpnet": "...", "bge-s": "...", ...}
    model_index_dirs # function -> per-model FAISS output dirs
)

# loaders / preprocess / chunk / embed
from loaders.file_loaders import load_all_documents_from_exports
from preprocess.cleaners import normalize_doc_text
from preprocess.dedupe import dedupe_documents
from chunkers.recursive import make_recursive_splitter
from utils.tokens import get_tiktoken_len
from embedding.embedder import get_embedder
from embedding.index_faiss import build_faiss


def hash_text(text: str) -> str:
    """Stable short id for a chunk."""
    return hashlib.sha1(text[:512].encode("utf-8", "ignore")).hexdigest()[:12]


def _load_all() -> List[Document]:
    docs = load_all_documents_from_exports(EXPORTS_DIR, FORMAT_DIRS)
    print(f"[load] documents: {len(docs)}")
    return docs


def _clean(docs: List[Document], lowercase: bool, remove_patterns) -> List[Document]:
    cleaned = [normalize_doc_text(d, lowercase=lowercase, remove_patterns=remove_patterns) for d in docs]
    cleaned = [d for d in cleaned if (d.page_content or "").strip()]
    print(f"[clean] after normalize: {len(cleaned)}")
    return cleaned


def _dedupe(docs: List[Document]) -> List[Document]:
    kept, stats = dedupe_documents(docs)
    print(f"[dedupe] kept={stats['kept']} dropped={stats['dropped']} short_skipped={stats.get('short_skipped',0)}")
    return kept


def make_hierarchical_chunks(docs: List[Document]) -> Dict[str, List[Document]]:
    """
    True structural hierarchy:
      g2048 (large) -> g0512 (medium) -> g0128 (small)
    Each chunk gets:
      - uid
      - parent_uid (+ parent_granularity)
      - granularity
    """
    print("[chunk] building hierarchical chunks...")
    hierarchy = {"g2048": [], "g0512": [], "g0128": []}

    # use tiktoken-based length fn once
    length_fn = get_tiktoken_len()

    splitters = {
        "g2048": make_recursive_splitter(chunk_size=2048, chunk_overlap=256, length_function=length_fn),
        "g0512": make_recursive_splitter(chunk_size=512,  chunk_overlap=64,  length_function=length_fn),
        "g0128": make_recursive_splitter(chunk_size=128,  chunk_overlap=16,  length_function=length_fn),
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


def _save_hierarchy_map(hierarchy: Dict[str, List[Document]], model_base: Path) -> None:
    """
    Persist compact maps so the interactive zoom tool can move deterministically
    without re-searching:
      - parent_map: uid -> {"granularity":..., "parent_uid":..., "parent_granularity":...}
      - children_map: uid -> {"granularity":..., "children":[child_uid,...]}
    These are saved under the model's base folder.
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
            if uid not in children_map:
                children_map[uid] = {"granularity": gran, "children": []}
            if parent_uid:
                if parent_uid not in children_map:
                    # if parent not seen yet, initialize it
                    parent_gran = d.metadata.get("parent_granularity", "g2048" if gran == "g0512" else "g0512")
                    children_map[parent_uid] = {"granularity": parent_gran, "children": []}
                children_map[parent_uid]["children"].append(uid)

    model_base.mkdir(parents=True, exist_ok=True)
    (model_base / "parent_map.json").write_text(json.dumps(parent_map, indent=2), encoding="utf-8")
    (model_base / "children_map.json").write_text(json.dumps(children_map, indent=2), encoding="utf-8")
    print(f"[hierarchy] saved maps → {model_base / 'parent_map.json'} , {model_base / 'children_map.json'}")


def _embed_and_index(granularity: str, chunks: List[Document], model_name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[embed] model: {model_name}")
    embedder = get_embedder(model_name)
    print(f"[index] building FAISS → {out_dir}")
    build_faiss(chunks, embedder, out_dir)
    print("[index] done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--models",
        type=str,
        default=",".join(EMBED_MODELS.keys()),
        help=f"Comma-separated model keys from: {list(EMBED_MODELS.keys())}",
    )
    ap.add_argument("--lower", action="store_true", help="Lowercase during cleaning")
    args = ap.parse_args()

    selected_models = [m.strip() for m in args.models.split(",") if m.strip() in EMBED_MODELS]
    if not selected_models:
        print("No valid models selected. Check --models.", file=sys.stderr)
        sys.exit(1)

    # 1) Load, clean, dedupe ONCE (shared text → cheaper build for many models)
    docs = _load_all()
    if not docs:
        print("No documents found. Check EXPORTS_DIR/FORMAT_DIRS in config.py", file=sys.stderr)
        sys.exit(1)

    # defer import to fetch settings after parse
    from config import LOWERCASE, REMOVE_LINES_REGEXES
    docs = _clean(docs, lowercase=(args.lower or LOWERCASE), remove_patterns=REMOVE_LINES_REGEXES)
    docs = _dedupe(docs)

    by_type = Counter(d.metadata.get("doc_type", "?") for d in docs)
    print(f"[stats] by doc_type: {dict(by_type)}")

    # 2) Build hierarchical chunks ONCE (independent of embedding model)
    hierarchy = make_hierarchical_chunks(docs)

    # 3) For each model: save maps + build FAISS per granularity
    for model_key in selected_models:
        model_name = EMBED_MODELS[model_key]
        # per-model base path (e.g., artifacts/indexes/mpnet/)
        idx_dirs = model_index_dirs(model_key)
        model_base = idx_dirs["g2048"].parent  # parent folder for this model

        print(f"\n=== Building indexes for model: {model_key} ({model_name}) ===")
        _save_hierarchy_map(hierarchy, model_base)

        for granularity, chunks in hierarchy.items():
            if not chunks:
                print(f"[warn] no chunks for {granularity}, skipping index")
                continue
            _embed_and_index(granularity, chunks, model_name, idx_dirs[granularity])

    print("\n[done] All selected models built.")


if __name__ == "__main__":
    main()
