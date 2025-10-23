# utils/tokens.py
from __future__ import annotations
import tiktoken

# model can be anything tokenized like GPT-3.5/4 encoding; cl100k_base is fine for general English
_DEF_ENCODING = "cl100k_base"

def get_tiktoken_len(model: str = _DEF_ENCODING):
    enc = tiktoken.get_encoding(model)
    def _len_fn(text: str) -> int:
        return len(enc.encode(text or ""))
    return _len_fn
