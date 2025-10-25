from pathlib import Path

# ---- ROOTS ----
REPO_ROOT = Path(__file__).resolve().parents[1]

# Input corpus (mixed PDF/DOCX/PPTX/MD/TXT with sidecar .meta.json files)
EXPORTS_DIR   = REPO_ROOT / "data/openstax_full" / "exports"

# All build artifacts (indexes, maps, reports, etc.)
ARTIFACTS_DIR = REPO_ROOT / "rag_pipeline" / "artifacts"

# Subfolders within EXPORTS_DIR to scan
FORMAT_DIRS = ["pdf", "docx", "pptx", "md", "txt"]

# ---- CHUNKING (multi-granularity) ----
# Token-based sizes using tiktoken length function
CHUNK_SPECS = {
    "g2048": {"chunk_size": 2048, "chunk_overlap": 256},  # coarse / large
    "g0512": {"chunk_size":  512, "chunk_overlap":  64},  # medium
    "g0128": {"chunk_size":  128, "chunk_overlap":  16},  # fine / small
}
GRANULARITIES = ["g2048", "g0512", "g0128"]

# ---- EMBEDDING MODELS (build all or a subset) ----
# Keys are short, filesystem-friendly IDs used for folder names.
EMBED_MODELS = {
    "mpnet":  "sentence-transformers/all-mpnet-base-v2",
    "bge-s":  "BAAI/bge-small-en-v1.5",
    "bge-b":  "BAAI/bge-base-en-v1.5",
    "e5":     "intfloat/e5-base-v2",
}
# Note: We no longer use a single EMBED_MODEL_KEY; build_index.py can build multiple.

def model_index_dirs(model_key: str) -> dict[str, Path]:
    """
    Where to store FAISS indexes and hierarchy maps for a given model.
    Example layout:
      rag_pipeline/artifacts/indexes/<model_key>/
        ├─ faiss_g2048/
        ├─ faiss_g0512/
        ├─ faiss_g0128/
        ├─ parent_map.json
        └─ children_map.json
    """
    base = ARTIFACTS_DIR / "indexes" / model_key
    return {
        "base":   base,
        "g2048":  base / "faiss_g2048",
        "g0512":  base / "faiss_g0512",
        "g0128":  base / "faiss_g0128",
        # Maps are saved by build_index.py directly into `base`
        "parent_map":   base / "parent_map.json",
        "children_map": base / "children_map.json",
    }

# ---- DEDUP ----
DEDUP_MIN_CHARS = 400      # skip very short fragments before simhash
DEDUP_SIMHASH_HAMMING = 8  # 0=very aggressive, 12=looser

# ---- CLEANING ----
LOWERCASE = False
REMOVE_LINES_REGEXES = [
    r"^\s*Figure\s+\d+.*$",
    r"^\s*Table\s+\d+.*$",
    r"^\s*Key\s+Terms\s*$",
    r"^\s*Chapter\s+Review\s*$",
]
