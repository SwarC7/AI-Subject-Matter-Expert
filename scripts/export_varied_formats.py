#!/usr/bin/env python3
"""
Convert cleaned OpenStax TXT into a MIX of PDF/DOCX/PPTX/MD/TXT
and attach metadata. Also writes metadata.csv and metadata.jsonl.

Input : data/openstax_full/clean/*.txt
Output: data/openstax_full/exports/{pdf,docx,pptx,md,txt}/...
        + sidecar *.meta.json
        + metadata.csv / metadata.jsonl / manifest.csv
"""

from __future__ import annotations
import csv, hashlib, json, re, textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

# --------- CONFIG ---------
IN_DIR  = Path("../data/openstax_full/clean")
OUT_DIR = Path("../data/openstax_full/exports")
AUTHOR  = "OpenStax (A&P 2e)"
SOURCE  = "OpenStax Anatomy & Physiology 2e"
SUBJECT_DEFAULT = "Human Anatomy & Physiology"

# (optional) CSV with columns: filename,url
URL_MAP_CSV = Path("data/openstax_full/url_map.csv")

CHAPTER_TO_SUBJECT = {
    1:"Intro / Overview",2:"Chemistry of Life",3:"Cells",4:"Tissues",
    5:"Integumentary",6:"Skeletal (Bone)",7:"Axial Skeleton",8:"Appendicular Skeleton",9:"Joints",
    10:"Muscle Tissue",11:"Muscular System",
    12:"Nervous System & Tissue",13:"CNS/PNS Anatomy",14:"Somatic Sensory/Motor",
    15:"Autonomic NS",16:"Neurological Exam",17:"Endocrine",
    18:"Blood",19:"Heart",20:"Vessels & Circulation",21:"Lymphatic & Immune",
    22:"Respiratory",23:"Digestive",24:"Metabolism & Nutrition",
    25:"Urinary",26:"Fluids/Electrolytes/Acid-Base",27:"Reproductive",28:"Development & Inheritance",
}

# --------- helpers ---------
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def det_bucket(name: str, buckets):
    # stable pseudo-random format selection
    i = int(hashlib.sha1(name.encode("utf-8")).hexdigest(), 16)
    return buckets[i % len(buckets)]

def first_heading(text: str) -> Optional[str]:
    for ln in text.splitlines():
        if ln.strip().startswith("#"):
            return re.sub(r"^#{1,6}\s+", "", ln.strip())
    return None

def parse_chapter_from_filename(name: str) -> Optional[int]:
    # ...-pages-14-2-central-processing.txt -> 14
    m = re.search(r"[-_/](\d{1,2})-(?:\d+|[a-z])?[-_]", name)
    if not m:
        m = re.search(r"[-_/](\d{1,2})-introduction", name)
    return int(m.group(1)) if m else None

def split_blocks(txt: str):
    blocks, buf = [], []
    for line in txt.splitlines():
        if line.strip().startswith("#"):
            if buf: blocks.append("\n".join(buf).strip()); buf=[]
            blocks.append(line.strip())
        elif line.strip()=="":
            if buf: blocks.append("\n".join(buf).strip()); buf=[]
        else:
            buf.append(line)
    if buf: blocks.append("\n".join(buf).strip())
    return [b for b in blocks if b]

def heading_level(s: str) -> int:
    m = re.match(r"^(#{1,6})\s+", s)
    return len(m.group(1)) if m else 0

def load_url_map(path: Path) -> Dict[str,str]:
    if not path.exists(): return {}
    mp = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            fn = row.get("filename","").strip()
            url = row.get("url","").strip()
            if fn and url: mp[fn] = url
    return mp

# --------- exporters ---------
def export_md(text: str, out_path: Path, meta: dict):
    fm = {
        "title": meta["title"], "subject": meta["subject"],
        "source": meta["source"], "url": meta.get("url",""),
        "timestamp": meta["timestamp"], "chapter": meta.get("chapter"),
        "keywords": meta.get("keywords", [])
    }
    front = "---\n" + "\n".join(f"{k}: {json.dumps(v, ensure_ascii=False)}" for k,v in fm.items()) + "\n---\n\n"
    out_path.write_text(front + text, encoding="utf-8")

def export_txt(text: str, out_path: Path, meta: dict):
    hdr = [
        f"# {meta['title']}",
        f"Subject: {meta['subject']}",
        f"Source:  {meta['source']}",
        f"URL:     {meta.get('url','')}",
        f"Time:    {meta['timestamp']}",
        f"Chapter: {meta.get('chapter')}",
        f"Keywords: {', '.join(meta.get('keywords', []))}",
        "",  # blank line
    ]
    out_path.write_text("\n".join(hdr) + text, encoding="utf-8")

def export_docx(text: str, out_path: Path, meta: dict):
    from docx import Document
    from docx.shared import Pt
    doc = Document()
    core = doc.core_properties
    core.title = meta["title"]; core.subject = meta["subject"]
    core.author = AUTHOR; core.keywords = ", ".join(meta.get("keywords", []))
    core.comments = f"{meta['source']} | {meta.get('url','')}"
    style = doc.styles["Normal"]; style.font.name = "Calibri"; style.font.size = Pt(11)
    for block in split_blocks(text):
        lvl = heading_level(block)
        if lvl:
            title = re.sub(r"^#{1,6}\s+", "", block).strip()
            doc.add_heading(title, level=min(lvl, 4))
        else:
            for para in block.split("\n\n"):
                doc.add_paragraph(para.strip())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)

def export_pptx(text: str, out_path: Path, meta: dict):
    from pptx import Presentation
    prs = Presentation()
    prs.core_properties.title = meta["title"]
    prs.core_properties.subject = meta["subject"]
    prs.core_properties.author = AUTHOR
    prs.core_properties.keywords = ", ".join(meta.get("keywords", []))
    layout_title = prs.slide_layouts[0]
    layout_content = prs.slide_layouts[1]
    blocks = split_blocks(text)
    current_title = first_heading(text) or meta["title"]
    body = []
    def flush():
        nonlocal body, current_title
        if not (current_title or body): return
        if body:
            slide = prs.slides.add_slide(layout_content)
            slide.shapes.title.text = current_title or meta["title"]
            tf = slide.placeholders[1].text_frame
            tf.clear()
            for i, b in enumerate(body):
                p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
                p.text = re.sub(r"\s+", " ", b).strip()
                p.level = 0
        else:
            slide = prs.slides.add_slide(layout_title)
            slide.shapes.title.text = current_title
        body = []
    for blk in blocks:
        lvl = heading_level(blk)
        if lvl and lvl <= 2:
            flush()
            current_title = re.sub(r"^#{1,6}\s+", "", blk).strip()
        elif lvl:
            body.append(re.sub(r"^#{1,6}\s+", "", blk).strip())
        else:
            body.append(blk)
    flush()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out_path)

def export_pdf(text: str, out_path: Path, meta: dict):
    from reportlab.lib.pagesizes import LETTER
    from reportlab.pdfgen import canvas
    from reportlab.lib.units import inch
    out_path.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(out_path), pagesize=LETTER)
    c.setAuthor(AUTHOR); c.setTitle(meta["title"])
    c.setSubject(meta["subject"])
    c.setKeywords(", ".join(meta.get("keywords", [])))
    width, height = LETTER
    left = 1.0 * inch; top = height - 1.0 * inch; lh = 12; y = top
    for block in split_blocks(text):
        lvl = heading_level(block)
        if lvl:
            title = re.sub(r"^#{1,6}\s+", "", block).strip()
            c.setFont("Helvetica-Bold", 14 if lvl == 1 else 12)
            for ln in textwrap.wrap(title, width=90):
                if y < 1*inch: c.showPage(); y = top
                c.drawString(left, y, ln); y -= lh*1.4
            c.setFont("Courier", 10)
        else:
            c.setFont("Courier", 10)
            para = re.sub(r"\s+", " ", block).strip()
            for ln in textwrap.wrap(para, width=95):
                if y < 1*inch: c.showPage(); y = top
                c.drawString(left, y, ln); y -= lh
            y -= lh*0.6
    c.save()

# --------- main ---------
def main():
    assert IN_DIR.exists(), f"Missing: {IN_DIR}"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subdirs = {fmt: OUT_DIR / fmt for fmt in ["pdf","docx","pptx","md","txt"]}
    for p in subdirs.values(): p.mkdir(parents=True, exist_ok=True)

    url_map = load_url_map(URL_MAP_CSV)
    files = sorted(IN_DIR.glob("*.txt"))
    buckets = ["pdf","docx","pptx","md","txt"]

    meta_jsonl = (OUT_DIR / "metadata.jsonl").open("w", encoding="utf-8")
    meta_csv_f = (OUT_DIR / "metadata.csv").open("w", encoding="utf-8", newline="")
    csv_writer = csv.DictWriter(meta_csv_f, fieldnames=[
        "source_txt","export_path","export_format","title","subject","chapter",
        "url","timestamp","keywords","source","context"
    ])
    csv_writer.writeheader()

    manifest_rows = []

    for fp in files:
        text = fp.read_text(encoding="utf-8", errors="ignore")
        chap = parse_chapter_from_filename(fp.name)
        subj = CHAPTER_TO_SUBJECT.get(chap, SUBJECT_DEFAULT)
        title = first_heading(text) or fp.stem.replace("-", " ").replace("_", " ")
        url = url_map.get(fp.name, "")
        ts = now_iso()
        keywords = [s for s in (f"Chapter {chap}" if chap else None, subj) if s]

        meta = {
            "title": title, "subject": subj, "chapter": chap,
            "source": SOURCE, "url": url, "timestamp": ts,
            "keywords": keywords, "context": fp.name,
        }

        fmt = det_bucket(fp.name, buckets)      # stable variety
        target = subdirs[fmt] / fp.with_suffix(f".{fmt}").name

        try:
            if fmt == "md":   export_md(text, target, meta)
            elif fmt == "txt": export_txt(text, target, meta)
            elif fmt == "docx": export_docx(text, target, meta)
            elif fmt == "pptx": export_pptx(text, target, meta)
            elif fmt == "pdf":  export_pdf(text, target, meta)
            error = ""
        except Exception as e:
            # fallback to TXT on any writer error
            fmt = "txt"; target = subdirs[fmt] / fp.with_suffix(".txt").name
            export_txt(text, target, meta)
            error = f"writer_error: {e}"

        # sidecar metadata per exported file
        target.with_suffix(target.suffix + ".meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        row = {
            "source_txt": fp.name, "export_path": str(target), "export_format": fmt,
            "title": meta["title"], "subject": meta["subject"], "chapter": meta["chapter"],
            "url": meta["url"], "timestamp": meta["timestamp"],
            "keywords": "|".join(meta["keywords"]), "source": meta["source"],
            "context": meta["context"],
        }
        csv_writer.writerow(row)
        meta_jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")
        manifest_rows.append([fp.name, fmt, str(target), error])

    meta_jsonl.close(); meta_csv_f.close()

    with (OUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["source_txt","export_format","export_path","error"])
        w.writerows(manifest_rows)

    # small summary
    counts = {}
    for _,fmt,_,_ in manifest_rows:
        counts[fmt] = counts.get(fmt,0)+1
    print(f"Done → {OUT_DIR}")
    for k,v in sorted(counts.items()):
        print(f"  {k}: {v}")

if __name__ == "__main__":
    main()
