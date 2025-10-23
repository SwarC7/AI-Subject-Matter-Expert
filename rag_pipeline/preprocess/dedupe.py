# preprocess/dedupe.py
from __future__ import annotations
import re, hashlib
from typing import Iterable, Tuple, Dict, List
from langchain_core.documents import Document
from collections import Counter

# ----------------------- normalization helpers -----------------------

_WORD_RE = re.compile(r"[a-z0-9]+")

def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()

def _tokens(text: str) -> List[str]:
    return _WORD_RE.findall(_normalize_text(text))

def _char_ngrams(text: str, n: int = 5) -> List[str]:
    s = _normalize_text(text)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    if len(s) < n:
        return [s] if s else []
    return [s[i:i+n] for i in range(len(s) - n + 1)]

def jaccard(a: List[str], b: List[str]) -> float:
    if not a or not b: 
        return 0.0
    A, B = set(a), set(b)
    inter = len(A & B)
    if inter == 0:
        return 0.0
    return inter / float(len(A | B))

def short_text_similarity(a: str, b: str) -> float:
    # mix token and char-5gram Jaccard; take the max (lenient)
    jt = jaccard(_tokens(a), _tokens(b))
    j5 = jaccard(_char_ngrams(a, 5), _char_ngrams(b, 5))
    return max(jt, j5)

# ---------------------------- SimHash --------------------------------

def _token_hash64(tok: str) -> int:
    h = hashlib.sha1(tok.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big", signed=False)

def simhash64(text: str) -> int:
    toks = _tokens(text)
    if not toks:
        return 0
    counts = Counter(toks)
    bits = [0]*64
    for tok, w in counts.items():
        hv = _token_hash64(tok)
        for i in range(64):
            bits[i] += w if (hv & (1 << i)) else -w
    sig = 0
    for i, v in enumerate(bits):
        if v >= 0:
            sig |= (1 << i)
    return sig

def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()

# --------------------------- Public API -------------------------------

def dedupe_documents(
    docs: Iterable[Document],
    min_chars: int = 1000,
    hamming_thresh: int = 0,
    short_len: int = 300,
    short_jaccard_thresh: float = 0.82,
) -> Tuple[List[Document], Dict[str, int]]:
    """
    Hybrid near-duplicate removal.
    - For docs < min_chars: keep (no dedupe) — they're too small to be reliable, but we still allow short-text dedupe vs *previous kept* if < short_len.
    - For docs >= min_chars:
        * if len < short_len: use Jaccard (token/char-5grams) vs previous kept; drop if >= short_jaccard_thresh
        * else: use 64-bit SimHash; drop if Hamming <= hamming_thresh
    Returns: (kept_docs, stats_dict)
    """
    kept: List[Document] = []
    sigs: List[int] = []           # simhash signatures for long docs
    kept_short_texts: List[str] = []  # cache of short doc texts

    dropped = 0
    short_skipped = 0

    for d in docs:
        text = d.page_content or ""
        L = len(text)

        # Very small docs: keep but count as skipped (not reliable)
        if L < min_chars:
            kept.append(d)
            short_skipped += 1
            # still track for short-text comparisons later
            if L < short_len:
                kept_short_texts.append(text)
            continue

        # Short-ish docs: use Jaccard
        if L < short_len:
            is_dup = False
            for prev in kept_short_texts:
                if short_text_similarity(text, prev) >= short_jaccard_thresh:
                    is_dup = True
                    break
            if is_dup:
                dropped += 1
                continue
            kept.append(d)
            kept_short_texts.append(text)
            continue

        # Long docs: SimHash
        sig = simhash64(text)
        is_dup = any(hamming64(sig, prev) <= hamming_thresh for prev in sigs)
        if is_dup:
            dropped += 1
            continue
        kept.append(d)
        sigs.append(sig)

    stats = {"kept": len(kept), "dropped": dropped, "short_skipped": short_skipped}
    return kept, stats
