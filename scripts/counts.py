from pathlib import Path
from collections import Counter, defaultdict
import csv

EXPORTS = Path("data/openstax_full/exports")
RAW_EXTS = {".pdf", ".docx", ".pptx", ".md", ".txt"}

counts = Counter()
sizes = defaultdict(int)
sidecars = Counter()

for p in EXPORTS.rglob("*"):
    if not p.is_file():
        continue
    name = p.name.lower()

    # sidecar check (e.g., foo.pdf.meta.json)
    for ext in RAW_EXTS:
        if name.endswith(ext + ".meta.json"):
            sidecars[ext] += 1
            break

    # raw doc check
    if p.suffix.lower() in RAW_EXTS:
        counts[p.suffix.lower()] += 1
        sizes[p.suffix.lower()] += p.stat().st_size

print("Raw docs by format:")
total = 0
for ext in sorted(RAW_EXTS):
    n = counts[ext]
    total += n
    print(f"  {ext[1:]}: {n} (bytes={sizes[ext]})")
print(f"Total raw docs: {total}")

print("\nSidecars (per raw type):")
for ext in sorted(RAW_EXTS):
    print(f"  {ext[1:]}.meta.json: {sidecars[ext]}")

# Optional: write CSV summary
out = EXPORTS / "file_counts_summary.csv"
with out.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["ext","raw_count","raw_bytes","sidecars"])
    for ext in sorted(RAW_EXTS):
        w.writerow([ext[1:], counts[ext], sizes[ext], sidecars[ext]])
print(f"\nWrote {out.resolve()}")
