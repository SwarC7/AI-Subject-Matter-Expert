#!/usr/bin/env python3
# clean_openstax_full.py  — FULL undergrad corpus cleaner with FIGURE REMOVAL
# Input : data/openstax_full/txt
# Output: data/openstax_full/clean
#
# Removes:
#   - figure captions/blocks and inline "(Figure 19.3)" / "(Fig. 19.3)" refs
# Keeps:
#   - headings, paragraphs, lists
#   - tables (converted to plain text)
#   - review/key-terms/etc (because this is the FULL corpus)

from pathlib import Path
import re, csv, math

IN_DIR  = Path("data/openstax_full/txt")
OUT_DIR = Path("data/openstax_full/clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)

try:
    import tiktoken
    ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    ENC = None

def tok_count(s: str) -> int:
    if ENC: return len(ENC.encode(s))
    return max(1, math.ceil(len(s)/4))

# ---------- cleaning primitives ----------

def normalize_newlines(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n")

def trim_boilerplate_edges(s: str) -> str:
    lines = [ln.strip() for ln in s.split("\n")]
    bad_prefixes = (
        "This website utilizes technologies",
        "OpenStax Assignable",
    )
    keep = [ln for ln in lines if not any(ln.startswith(p) for p in bad_prefixes)]
    return "\n".join(keep)

def fix_hyphenation(s: str) -> str:
    # join wrap hyphenation: "func-\ntion" -> "function" (letters on both sides)
    pat = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")
    while True:
        new = pat.sub(r"\1\2", s)
        if new == s: break
        s = new
    return s

def remove_inline_figure_refs(s: str) -> str:
    # remove inline "(Figure 19.3)", "(Fig. 3.2A)", "see Figure 22.4" etc.
    s = re.sub(r"\((?:[Ss]ee\s+)?(?:Figure|Fig\.)\s*\d+(?:\.\d+)?[A-Za-z]?\)", "", s)
    s = re.sub(r"\b(?:[Ss]ee\s+)?(?:Figure|Fig\.)\s*\d+(?:\.\d+)?[A-Za-z]?\b", "", s)
    # collapse double spaces made by removals
    s = re.sub(r" {2,}", " ", s)
    return s

def unwrap_paragraphs(s: str) -> str:
    out, buf = [], []
    def flush():
        if buf:
            out.append(" ".join(x.strip() for x in buf).strip())
            buf.clear()
    for ln in s.split("\n"):
        if not ln.strip():
            flush(); out.append(""); continue
        if ln.startswith("#"):
            flush(); out.append(ln.strip()); continue
        if re.match(r"^\s*([-*•]|\d+\.)\s+", ln):
            flush(); out.append(normalize_list_item(ln)); continue
        # drop figure caption lines early (common patterns)
        if re.match(r"^\s*(Figure\s*:|Figure\s+\d+|Fig\.\s*\d+)", ln, flags=re.IGNORECASE):
            continue
        buf.append(ln)
    flush()
    return "\n".join(out)

def normalize_list_item(ln: str) -> str:
    t = re.sub(r"^\s*([-*•]|\d+\.)\s+", "- ", ln.strip())
    t = re.sub(r"\s{2,}", " ", t)
    return t

def compact_and_keep_tables(s: str) -> str:
    # Normalize "Table:" labels to one line; keep them (valuable text)
    s = re.sub(r"\n?Table:\s*", "\nTable: ", s)
    return s

def drop_residual_figure_blocks(s: str) -> str:
    # Remove any remaining standalone Figure: captions that slipped through
    lines = []
    for ln in s.split("\n"):
        if re.match(r"^\s*Figure:\s+", ln, flags=re.IGNORECASE):
            continue
        lines.append(ln)
    return "\n".join(lines)

def normalize_whitespace_blocks(s: str) -> str:
    s = re.sub(r"[ \t]+$", "", s, flags=re.MULTILINE)
    s = re.sub(r"\n{3,}", "\n\n", s).strip()
    return s + "\n"

def clean_text(raw: str) -> str:
    if not raw.strip(): return ""
    s = normalize_newlines(raw)
    s = trim_boilerplate_edges(s)
    s = fix_hyphenation(s)
    s = remove_inline_figure_refs(s)
    s = unwrap_paragraphs(s)        # also drops many figure-caption lines
    s = drop_residual_figure_blocks(s)
    s = compact_and_keep_tables(s)
    s = normalize_whitespace_blocks(s)
    return s

# ---------- main ----------

def main():
    rows = []
    total_before = total_after = 0
    files = sorted(IN_DIR.glob("*.txt"))

    for fp in files:
        raw = fp.read_text(encoding="utf-8", errors="ignore")
        before = tok_count(raw)
        cleaned = clean_text(raw)
        after = tok_count(cleaned)

        if cleaned.strip():
            out_path = OUT_DIR / fp.name
            out_path.write_text(cleaned, encoding="utf-8")
        else:
            out_path = None

        rows.append({
            "filename": fp.name,
            "tokens_before": before,
            "tokens_after": after,
            "chars_before": len(raw),
            "chars_after": len(cleaned),
            "wrote_to": str(out_path) if out_path else "",
        })
        total_before += before
        total_after  += after

    mani = OUT_DIR / "clean_manifest.csv"
    with mani.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
        w.writerow({
            "filename": "__TOTAL__",
            "tokens_before": total_before,
            "tokens_after": total_after,
            "chars_before": sum(r["chars_before"] for r in rows),
            "chars_after": sum(r["chars_after"] for r in rows),
            "wrote_to": str(OUT_DIR)
        })

    print(f"Cleaned {len(rows)} files → {OUT_DIR}")
    print(f"Tokens: before {total_before:,} → after {total_after:,}")

if __name__ == "__main__":
    main()
