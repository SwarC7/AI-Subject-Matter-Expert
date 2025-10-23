#!/usr/bin/env python3
# openstax_collect_both.py
# Reads openstax_urls.txt and produces TWO corpora:
#   - data/openstax_neet  (curated subset for NEET)
#   - data/openstax_full  (everything, incl. key-terms/review pages)
#
# No CLI flags. Just:  python openstax_collect_both.py

import re, time, csv
from pathlib import Path
from typing import Optional, Tuple, List, Dict
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup

# ------------------ config ------------------
URLS_FILE = Path("openstax_urls.txt")
DELAY_SEC = 1.2                              # be polite to OpenStax
BOOK_HOST = "openstax.org"
BOOK_PATH = "/books/anatomy-and-physiology-2e/pages/"
UA = {"User-Agent": "NEET-RAG-Collector/1.0 (+noncommercial academic use)"}
ATTRIBUTION = "OpenStax, Anatomy & Physiology 2e. CC BY 4.0."
LICENSE = "CC BY 4.0"

OUTS = {
    "neet": {
        "root": Path("data/openstax_neet"),
        "raw":  Path("data/openstax_neet/raw"),
        "txt":  Path("data/openstax_neet/txt"),
        "manifest": Path("data/openstax_neet/manifest.csv"),
    },
    "full": {
        "root": Path("data/openstax_full"),
        "raw":  Path("data/openstax_full/raw"),
        "txt":  Path("data/openstax_full/txt"),
        "manifest": Path("data/openstax_full/manifest.csv"),
    }
}

# ------------------ helpers ------------------
def ensure_dirs():
    for m in OUTS.values():
        m["raw"].mkdir(parents=True, exist_ok=True)
        m["txt"].mkdir(parents=True, exist_ok=True)
        if not m["manifest"].exists():
            with m["manifest"].open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow([
                    "mode","chapter","section","slug","title","h1","h2","tags",
                    "source_url","file_html","file_txt","license","attribution"
                ])

def parse_page_slug(url: str) -> Tuple[Optional[int], Optional[str], str]:
    """
    Returns (chapter_number, section_key, slug)
    Examples:
      /pages/19-3-cardiac-cycle          -> (19, '3', '19-3-cardiac-cycle')
      /pages/19-key-terms                -> (19, 'key-terms', '19-key-terms')
      /pages/22-introduction             -> (22, 'introduction', '22-introduction')
      /pages/index                       -> (None, None, 'index')
    """
    p = urlparse(url)
    slug = p.path.split("/pages/")[-1].strip("/")
    if slug == "" or slug == "index":
        return (None, None, "index")
    m = re.match(r"^(\d+)-(.*)$", slug)
    if not m:
        return (None, None, slug)
    chap = int(m.group(1))
    rest = m.group(2)
    m2 = re.match(r"^(\d+)(?:-|$)", rest)
    section_key = m2.group(1) if m2 else (rest.split("-")[0] if "-" in rest else rest)
    return (chap, section_key, slug)

# Chapter tags (light metadata)
CHAPTER_TAGS: Dict[int, List[str]] = {
    18:["blood","cardiovascular"], 19:["heart","cardiovascular"], 20:["vessels","cardiovascular"],
    21:["immune","lymphatic"], 22:["respiratory"], 23:["digestive"], 24:["metabolism"],
    25:["urinary","kidney"], 26:["fluids","electrolytes","acid-base"],
    12:["nervous","neurophysiology"], 13:["nervous","cns-pns"], 14:["somatic"], 15:["autonomic"],
    16:["neuro-exam"], 17:["endocrine","hormones"],
    10:["muscle"], 11:["muscular-anatomy"], 5:["integument"], 6:["bone-tissue"],
    7:["axial-skeleton"], 8:["appendicular-skeleton"], 9:["joints"],
    1:["anatomy-intro"], 2:["chemistry"], 3:["cells"], 4:["tissues"],
}

# Pages to skip in NEET mode (keep them in FULL)
SKIP_SECTION_SLUGS_NEET = {"key-terms", "chapter-review", "review-questions", "critical-thinking-questions", "index"}

NEET_KEEP_CHAPTERS = {
    10, 12, 15, 17, 18, 19, 20, 21, 22, 23, 25, 26
}
NEET_SOFT_SKIP_CHAPTERS = {7, 8, 11, 13, 14, 16, 24, 27, 28}
NEET_DIGESTIVE_KEEP = {"5","6","7"}  # 23.5–23.7

def neet_should_keep(url: str) -> bool:
    chap, section_key, slug = parse_page_slug(url)
    if slug in SKIP_SECTION_SLUGS_NEET or chap is None:
        return False
    if chap not in NEET_KEEP_CHAPTERS or chap in NEET_SOFT_SKIP_CHAPTERS:
        return False
    if chap == 10 and section_key not in {"2","3","4","7","8","introduction"}:
        return False
    if chap == 12 and section_key not in {"1","2","3","4","5","introduction"}:
        return False
    if chap == 15 and section_key not in {"1","2","3","introduction"}:
        return False
    if chap == 17 and section_key not in {"1","2","3","4","6","8","9","introduction"}:
        return False
    if chap == 22 and section_key not in {"1","2","3","4","5","introduction"}:
        return False
    if chap == 23 and section_key not in (NEET_DIGESTIVE_KEEP | {"introduction"}):
        return False
    if chap == 25 and section_key not in {"3","4","5","6","7","8","9","introduction"}:
        return False
    if chap == 26 and section_key not in {"1","2","3","4","introduction"}:
        return False
    return True

def fetch_html(url: str) -> Optional[str]:
    try:
        r = requests.get(url, headers=UA, timeout=30)
        r.raise_for_status()
        return r.text
    except Exception as e:
        print(f"[skip] {url} -> {e}")
        return None

def extract_titles(html: str) -> Tuple[str,str,str]:
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.get_text(strip=True) if soup.title else "").replace("\n"," ").strip()
    h1 = soup.find("h1")
    h2 = soup.find("h2")
    return title, (h1.get_text(strip=True) if h1 else ""), (h2.get_text(strip=True) if h2 else "")

def clean_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    main = soup.find("main") or soup
    for bad in main.select("script, style, nav, header, footer, aside"):
        bad.decompose()
    parts: List[str] = []

    def push(s: str):
        s = re.sub(r"\s+\n", "\n", s.strip())
        s = re.sub(r"\n{3,}", "\n\n", s)
        if s: parts.append(s)

    def table_to_text(tbl) -> str:
        rows = []
        for tr in tbl.find_all("tr"):
            cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th","td"])]
            if cells: rows.append(" | ".join(cells))
        return "\n".join(rows)

    for el in main.descendants:
        name = getattr(el, "name", None)
        if not name: continue
        n = name.lower()
        if n in ("h1","h2","h3"):
            level = int(n[1])
            push(f"{'#'*level} {el.get_text(' ', strip=True)}")
        elif n == "p":
            push(el.get_text(" ", strip=True))
        elif n in ("ul","ol"):
            items = [li.get_text(" ", strip=True) for li in el.find_all("li", recursive=False)]
            if items:
                bullet = "-" if n == "ul" else "1."
                push("\n".join(f"{bullet} {t}" for t in items))
        elif n == "figcaption":
            push("Figure: " + el.get_text(" ", strip=True))
        elif n == "table":
            ttext = table_to_text(el)
            if ttext.strip():
                push("Table:\n" + ttext)

    return "\n\n".join(parts)

def safe_name(url: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+","-", url.strip("/"))[-96:]

def write_row(mode: str, chap: Optional[int], section_key: Optional[str], slug: str,
              title: str, h1: str, h2: str, tags: List[str],
              url: str, f_html: Path, f_txt: Optional[Path]):
    mani = OUTS[mode]["manifest"]
    with mani.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            mode, chap if chap is not None else "", section_key or "", slug,
            title, h1, h2, ";".join(tags),
            url, str(f_html), (str(f_txt) if f_txt else ""), LICENSE, ATTRIBUTION
        ])

def run():
    ensure_dirs()
    urls = [u.strip() for u in URLS_FILE.read_text(encoding="utf-8").splitlines() if u.strip()]
    seen = set()

    for url in urls:
        if url in seen:
            continue
        seen.add(url)

        p = urlparse(url)
        if p.netloc != BOOK_HOST or BOOK_PATH not in p.path:
            print(f"[skip:out-of-scope] {url}")
            continue

        html = fetch_html(url)
        if html is None:
            continue

        chap, section_key, slug = parse_page_slug(url)
        title, h1, h2 = extract_titles(html)
        tags = sorted(set(CHAPTER_TAGS.get(chap, []))) if chap else []

        # Save raw HTML to both corpora (mirrored file names)
        stem = safe_name(url)
        html_neet = OUTS["neet"]["raw"] / f"{stem}.html"
        html_full = OUTS["full"]["raw"] / f"{stem}.html"
        html_neet.write_text(html, encoding="utf-8")
        if html_full != html_neet:
            html_full.write_text(html, encoding="utf-8")

        # Clean text once
        text = clean_text(html)

        # FULL: keep EVERYTHING from your list (including key-terms/review)
        txt_full = OUTS["full"]["txt"] / f"{stem}.txt"
        txt_full.write_text(text, encoding="utf-8")
        write_row("full", chap, section_key, slug, title, h1, h2, tags, url, html_full, txt_full)

        # NEET: apply curated filter
        if neet_should_keep(url):
            txt_neet = OUTS["neet"]["txt"] / f"{stem}.txt"
            txt_neet.write_text(text, encoding="utf-8")
            write_row("neet", chap, section_key, slug, title, h1, h2, tags, url, html_neet, txt_neet)
            print(f"[KEEP  neet] {url}")
        else:
            write_row("neet", chap, section_key, slug, title, h1, h2, tags, url, html_neet, None)
            print(f"[PASS  neet] {url}")

        time.sleep(DELAY_SEC)

    print("\nDone.")
    print("NEET manifest :", OUTS['neet']["manifest"])
    print("FULL manifest :", OUTS['full']["manifest"])

if __name__ == "__main__":
    run()
