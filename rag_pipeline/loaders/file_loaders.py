# loaders/file_loaders.py
from __future__ import annotations
import json, re
from pathlib import Path
from typing import List, Dict, Any
from langchain.docstore.document import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredMarkdownLoader, TextLoader

def _read_sidecar_meta(path: Path) -> Dict[str, Any]:
    sc = path.with_suffix(path.suffix + ".meta.json")
    if sc.exists():
        try:
            return json.loads(sc.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}

def _postprocess_text(txt: str) -> str:
    # Small normalization; we keep it gentle (you already cleaned upstream)
    # Strip obvious export headers we added in TXT/MD front-matter if present
    # but leave YAML front-matter in MD (useful as metadata)
    # Remove consecutive blank lines > 2
    txt = re.sub(r"\n{3,}", "\n\n", txt)
    return txt.strip()

def _doc_from_text(text: str, source: Path, meta_extra: Dict[str, Any]) -> Document:
    meta = {
        "source_path": str(source),
        "filename": source.name,
        "doc_type": source.suffix.lstrip(".").lower(),
        **meta_extra
    }
    return Document(page_content=_postprocess_text(text), metadata=meta)

def _load_pdf(path: Path) -> List[Document]:
    docs = []
    try:
        for d in PyPDFLoader(str(path)).load():
            # Reduce per-page metadata; keep our sidecar if exists
            meta = _read_sidecar_meta(path)
            merged = {**d.metadata, **meta}
            docs.append(Document(page_content=_postprocess_text(d.page_content),
                                 metadata={**merged, "source_path": str(path), "filename": path.name, "doc_type": "pdf"}))
    except Exception as e:
        print(f"[load:skip] {path} → {e}")
    return docs

def _load_docx(path: Path) -> List[Document]:
    # Docx2txtLoader never hits the network
    try:
        text = Docx2txtLoader(str(path)).load()[0].page_content
        return [_doc_from_text(text, path, _read_sidecar_meta(path))]
    except Exception as e:
        print(f"[load:skip] {path} → {e}")
        return []

def _load_pptx(path: Path) -> List[Document]:
    # Minimal extractor via python-pptx; no remote calls
    try:
        from pptx import Presentation
        prs = Presentation(str(path))
        slides = []
        for i, s in enumerate(prs.slides, start=1):
            parts = []
            if s.shapes.title and s.shapes.title.text:
                parts.append(s.shapes.title.text)
            for shp in s.shapes:
                if hasattr(shp, "text") and shp.text:
                    parts.append(shp.text)
            txt = ("\n".join(parts)).strip()
            if txt:
                meta = _read_sidecar_meta(path)
                slides.append(Document(
                    page_content=_postprocess_text(txt),
                    metadata={**meta, "source_path": str(path), "filename": path.name,
                              "doc_type": "pptx", "slide": i}
                ))
        return slides
    except Exception as e:
        print(f"[load:skip] {path} → {e}")
        return []

def _load_md(path: Path) -> List[Document]:
    try:
        # UnstructuredMarkdownLoader is local; alternatively just read text
        text = UnstructuredMarkdownLoader(str(path)).load()[0].page_content
        return [_doc_from_text(text, path, _read_sidecar_meta(path))]
    except Exception:
        # fallback to plain read
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
            return [_doc_from_text(text, path, _read_sidecar_meta(path))]
        except Exception as e:
            print(f"[load:skip] {path} → {e}")
            return []

def _load_txt(path: Path) -> List[Document]:
    try:
        text = TextLoader(str(path), encoding="utf-8").load()[0].page_content
        return [_doc_from_text(text, path, _read_sidecar_meta(path))]
    except Exception as e:
        print(f"[load:skip] {path} → {e}")
        return []

LOADERS = {
    ".pdf":  _load_pdf,
    ".docx": _load_docx,
    ".pptx": _load_pptx,
    ".md":   _load_md,
    ".txt":  _load_txt,
}

def load_all_documents_from_exports(exports_dir: Path, format_dirs: list[str]) -> List[Document]:
    docs: List[Document] = []
    for sub in format_dirs:
        folder = exports_dir / sub
        if not folder.exists():
            continue
        for p in folder.glob("*.*"):
            if p.suffix == ".json":  # skip sidecars
                continue
            fn = LOADERS.get(p.suffix.lower())
            if not fn:
                continue
            docs.extend(fn(p))
    print(f"[load] documents: {len(docs)}")
    return docs
