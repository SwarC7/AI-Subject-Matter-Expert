from pathlib import Path

# ---- DATA ROOTS ----

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPORTS_DIR   = REPO_ROOT / "data/openstax_full/exports"
ARTIFACTS_DIR = REPO_ROOT / "rag_pipeline" / "artifacts"

# sub-index names by granularity
INDEX_DIRS = {
    "g2048": ARTIFACTS_DIR / "faiss_g2048",
    "g0512": ARTIFACTS_DIR / "faiss_g0512",
    "g0128": ARTIFACTS_DIR / "faiss_g0128",
}

# loaders will scan these subdirs inside EXPORTS_DIR
FORMAT_DIRS = ["pdf", "docx", "pptx", "md", "txt"]

# ---- CHUNKING ----
# token-based sizes (tiktoken length_fn)
CHUNK_SPECS = {
    "g2048": {"chunk_size": 2048, "chunk_overlap": 256},
    "g0512": {"chunk_size":  512, "chunk_overlap":  64},
    "g0128": {"chunk_size":  128, "chunk_overlap":  16},
}

# ---- EMBEDDINGS ----
# baseline + alternative (evaluate both)
EMBED_MODELS = {
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "bge":   "BAAI/bge-small-en-v1.5",
}
EMBED_MODEL_KEY = "mpnet"  # pick default to build now

# ---- DEDUPE ----
DEDUP_MIN_CHARS = 400    # skip very short fragments
DEDUP_SIMHASH_HAMMING = 8  # smaller => more aggressive dedupe

# ---- MISC ----
LOWERCASE = False          # turn on if you want lowercased text
REMOVE_LINES_REGEXES = [
    r"^\s*Figure\s+\d+.*$",
    r"^\s*Table\s+\d+.*$",
    r"^\s*Key\s+Terms\s*$",
    r"^\s*Chapter\s+Review\s*$",
]
