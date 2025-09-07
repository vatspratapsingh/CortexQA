from __future__ import annotations
from typing import List
import re


def normalize_whitespace(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, target_chunk_tokens: int = 500, overlap_tokens: int = 100) -> List[str]:
    """Chunk raw text into overlapping segments using a word approximation.

    This uses simple whitespace tokenization as a proxy for tokens.
    """
    clean = normalize_whitespace(text)
    if not clean:
        return []
    words = clean.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + target_chunk_tokens, len(words))
        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))
        if end == len(words):
            break
        start = end - overlap_tokens if overlap_tokens > 0 else end
        start = max(start, 0)
    return chunks
