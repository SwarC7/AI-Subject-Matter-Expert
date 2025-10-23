#!/usr/bin/env python3
# count_tokens_dir.py
# Count lines/chars/words/tokens for all .txt files in a folder (non-recursive by default)

import argparse, os, csv, math
from pathlib import Path

try:
    import tiktoken
    ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    ENC = None

def token_count(s: str) -> int:
    if ENC:
        return len(ENC.encode(s))
    # fallback rough estimate
    return max(1, math.ceil(len(s) / 4))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="Directory containing .txt files")
    ap.add_argument("--csv", default="", help="Optional CSV output path")
    ap.add_argument("--recursive", action="store_true", help="Recurse into subfolders")
    args = ap.parse_args()

    root = Path(args.dir)
    files = (root.rglob("*.txt") if args.recursive else root.glob("*.txt"))

    rows = []
    total = dict(sizeB=0, lines=0, chars=0, words=0, tokens_exact=0)

    for f in sorted(files):
        try:
            text = f.read_text(encoding="utf-8", errors="ignore")
        except Exception as e:
            print(f"[skip] {f} -> {e}")
            continue
        sizeB = f.stat().st_size
        lines = text.count("\n") + 1 if text else 0
        chars = len(text)
        words = len(text.split())
        tokens = token_count(text)

        rows.append({
            "filename": f.name,
            "sizeB": sizeB,
            "lines": lines,
            "chars": chars,
            "words": words,
            "tokens_exact": tokens,
            "est_chars/4": math.ceil(chars/4),
            "est_words*1.3": math.ceil(words*1.3),
        })

        total["sizeB"] += sizeB
        total["lines"] += lines
        total["chars"] += chars
        total["words"] += words
        total["tokens_exact"] += tokens

    # print a simple table
    colw = 63
    print(f"{'filename':{colw}} | {'sizeB':>6} | {'lines':>5} | {'chars':>6} | {'words':>6} | {'tokens_exact':>12} | {'est_chars/4':>11} | {'est_words*1.3':>14}")
    print("-"*colw + "+-------+-------+--------+--------+--------------+-------------+--------------")
    for r in rows:
        print(f"{r['filename']:{colw}} | {r['sizeB']:>6} | {r['lines']:>5} | {r['chars']:>6} | {r['words']:>6} | {r['tokens_exact']:>12} | {r['est_chars/4']:>11} | {r['est_words*1.3']:>14}")
    print("-"*colw + "+-------+-------+--------+--------+--------------+-------------+--------------")
    print(f"{'__TOTAL__':{colw}} | {total['sizeB']:>6} | {total['lines']:>5} | {total['chars']:>6} | {total['words']:>6} | {total['tokens_exact']:>12} | {math.ceil(total['chars']/4):>11} | {math.ceil(total['words']*1.3):>14}")

    # optional CSV
    if args.csv:
        outp = Path(args.csv)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with outp.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["filename"])
            w.writeheader()
            w.writerows(rows)
            # add total row
            w.writerow({
                "filename": "__TOTAL__",
                "sizeB": total["sizeB"],
                "lines": total["lines"],
                "chars": total["chars"],
                "words": total["words"],
                "tokens_exact": total["tokens_exact"],
                "est_chars/4": math.ceil(total["chars"]/4),
                "est_words*1.3": math.ceil(total["words"]*1.3),
            })
        print(f"\nCSV written to: {outp}")

if __name__ == "__main__":
    main()
