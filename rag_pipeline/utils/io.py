from pathlib import Path
from typing import Iterable, List

def glob_many(roots: Iterable[Path], patterns: Iterable[str]) -> List[Path]:
    out = []
    for root in roots:
        for pat in patterns:
            out.extend(sorted(root.glob(pat)))
    return out

def read_text_safe(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")
