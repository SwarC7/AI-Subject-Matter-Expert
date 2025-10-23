# query_demo_citations.py
from pathlib import Path
from datetime import datetime
from csv import DictWriter
from hashlib import sha1

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings  # pip install langchain-huggingface

ART = Path("artifacts")
INDEX_DIRS = {
    "g2048": ART / "faiss_g2048",
    "g0512": ART / "faiss_g0512",
    "g0128": ART / "faiss_g0128",
}
EMBED_MODEL = "sentence-transformers/all-mpnet-base-v2"

OUT_TXT  = ART / "demo_with_citations.txt"
OUT_CSV  = ART / "demo_hits.csv"

def load_vs(path: Path):
    embedder = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return FAISS.load_local(
        folder_path=str(path),
        embeddings=embedder,
        allow_dangerous_deserialization=True,
    )

def chunk_id(text: str, meta: dict) -> str:
    """Stable-ish id for a chunk for traceability."""
    basis = (meta.get("filename","") + "|" + meta.get("export_path","") + "|" + text[:256]).encode("utf-8", "ignore")
    return sha1(basis).hexdigest()[:12]

def format_citation(meta: dict) -> str:
    """
    Build a human-readable citation string.
    We try (in order): url, export_path, filename. Include chapter/subject and doc_type.
    """
    title = meta.get("title") or meta.get("source") or meta.get("filename") or "Unknown"
    parts = [title]

    # chapter/subject
    chap = meta.get("chapter")
    subj = meta.get("subject")
    if chap is not None or subj:
        tag = []
        if subj: tag.append(subj)
        if chap is not None: tag.append(f"Chapter {chap}")
        parts.append(f"({' · '.join(tag)})")

    # where to find it
    url = meta.get("url")
    if url:
        parts.append(f"[URL: {url}]")
    elif meta.get("export_path"):
        parts.append(f"[file: {meta.get('export_path')}]")
    elif meta.get("filename"):
        parts.append(f"[file: {meta.get('filename')}]")

    # type + timestamp if present
    dt = meta.get("doc_type")
    ts = meta.get("timestamp")
    tail = []
    if dt: tail.append(dt.upper())
    if ts: tail.append(ts)
    if tail:
        parts.append(f"[{' · '.join(tail)}]")

    return " ".join(parts)

def run_queries(queries, k=1):
    ART.mkdir(parents=True, exist_ok=True)
    header = f"# Demo retrieval run with citations\n# Model: {EMBED_MODEL}\n# Time: {datetime.utcnow().isoformat()}Z\n"
    out_lines = [header]

    # CSV setup
    csv_rows = []
    csv_fields = [
        "granularity","rank","query","chunk_id","preview",
        "title","subject","chapter","doc_type","filename","export_path","url","timestamp"
    ]

    for q in queries:
        for g_name, g_path in INDEX_DIRS.items():
            vs = load_vs(g_path)
            docs = vs.similarity_search(q, k=k)
            out_lines.append(f"\n=== {g_name} :: {q} ===")
            for i, d in enumerate(docs, 1):
                meta = d.metadata or {}
                cid = chunk_id(d.page_content or "", meta)
                preview = (d.page_content or "").replace("\n"," ")[:500] + " ..."
                cite = format_citation(meta)

                out_lines.append(f"{i:>2}. {cite}")
                out_lines.append(f"    — {preview}")
                # CSV row
                csv_rows.append({
                    "granularity": g_name,
                    "rank": i,
                    "query": q,
                    "chunk_id": cid,
                    "preview": preview,
                    "title": meta.get("title") or meta.get("source") or "",
                    "subject": meta.get("subject") or "",
                    "chapter": meta.get("chapter"),
                    "doc_type": meta.get("doc_type") or "",
                    "filename": meta.get("filename") or "",
                    "export_path": meta.get("export_path") or "",
                    "url": meta.get("url") or "",
                    "timestamp": meta.get("timestamp") or "",
                })

    OUT_TXT.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        w.writerows(csv_rows)

    print(f"Wrote:\n - {OUT_TXT.resolve()}\n - {OUT_CSV.resolve()}")

if __name__ == "__main__":
    queries = [
        "what is cancer",
    ]
    run_queries(queries)
