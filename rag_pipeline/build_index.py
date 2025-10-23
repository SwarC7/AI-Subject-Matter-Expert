# build_index.py
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import List, Tuple  # <-- missing before

from langchain_core.documents import Document

from config import (
    EXPORTS_DIR,
    FORMAT_DIRS,
    ARTIFACTS_DIR,
    INDEX_DIRS,
    CHUNK_SPECS,
    EMBED_MODELS,
    EMBED_MODEL_KEY,
    LOWERCASE,
    REMOVE_LINES_REGEXES,
)

# loaders / preprocess / chunk / embed
from loaders.file_loaders import load_all_documents_from_exports
from preprocess.cleaners import normalize_doc_text
from preprocess.dedupe import dedupe_documents
from chunkers.recursive import make_recursive_splitter, chunk_documents
from utils.tokens import get_tiktoken_len
from embedding.embedder import get_embedder
from embedding.index_faiss import build_faiss


def _load_all() -> List[Document]:
    docs = load_all_documents_from_exports(EXPORTS_DIR, FORMAT_DIRS)
    print(f"[load] documents: {len(docs)}")
    return docs


def _clean(docs: List[Document]) -> List[Document]:
    # light normalization suitable for OpenStax exports
    cleaned = [normalize_doc_text(d, lowercase=LOWERCASE, remove_patterns=REMOVE_LINES_REGEXES) for d in docs]
    # drop empties
    cleaned = [d for d in cleaned if (d.page_content or "").strip()]
    print(f"[clean] after normalize: {len(cleaned)}")
    return cleaned


def _dedupe(docs: List[Document]) -> List[Document]:
    kept, stats = dedupe_documents(docs)
    print(f"[dedupe] kept={stats['kept']} dropped={stats['dropped']} short_skipped={stats.get('short_skipped',0)}")
    return kept
def _chunk_all(docs: List[Document]) -> List[Tuple[str, List[Document]]]:
    outputs: List[Tuple[str, List[Document]]] = []
    length_fn = get_tiktoken_len()  # <-- instantiate once

    for g, spec in CHUNK_SPECS.items():
        splitter = make_recursive_splitter(
            chunk_size=spec["chunk_size"],
            chunk_overlap=spec["chunk_overlap"],
            separators=None,
            length_function=length_fn,   # <-- pass the callable, not factory
        )
        chunks = chunk_documents(docs, splitter)
        print(f"[chunk] {g} size={spec['chunk_size']} overlap={spec['chunk_overlap']}")
        print(f"[chunk] → {len(chunks)} chunks")
        outputs.append((g, chunks))
    return outputs

def _embed_and_index(granularity: str, chunks: List[Document]) -> None:
    out_dir = INDEX_DIRS[granularity]
    out_dir.mkdir(parents=True, exist_ok=True)

    model_name = EMBED_MODELS[EMBED_MODEL_KEY]
    print(f"[embed] model: {model_name}")
    embedder = get_embedder(model_name)

    print(f"[index] building FAISS → {out_dir}")
    build_faiss(chunks, embedder, out_dir)
    print("[index] done.")


def main():
    docs = _load_all()
    if not docs:
        print("No documents found. Check EXPORTS_DIR/FORMAT_DIRS in config.py", file=sys.stderr)
        sys.exit(1)

    docs = _clean(docs)
    docs = _dedupe(docs)

    # quick sanity stats
    by_type = Counter(d.metadata.get("doc_type", "?") for d in docs)
    print(f"[stats] by doc_type: {dict(by_type)}")

    granularity_sets = _chunk_all(docs)

    # build one index per granularity
    for g, chunks in granularity_sets:
        if not chunks:
            print(f"[warn] no chunks for {g}, skipping index")
            continue
        _embed_and_index(g, chunks)


if __name__ == "__main__":
    main()
