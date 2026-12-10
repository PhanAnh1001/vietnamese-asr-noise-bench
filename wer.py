"""Vietnamese text normalisation and word error rate."""
from __future__ import annotations

import unicodedata
from typing import Sequence

# Unicode general categories starting with "P" are punctuation; "S" covers symbols like quotes.
_STRIP_CATEGORY_PREFIXES: tuple[str, ...] = ("P", "S")


def normalize_text(text: str) -> str:
    """NFC, lowercase, punctuation -> space, collapse spaces; tone marks are kept."""
    text = unicodedata.normalize("NFC", text).lower()
    kept = (" " if unicodedata.category(ch).startswith(_STRIP_CATEGORY_PREFIXES) else ch for ch in text)
    return " ".join("".join(kept).split())


def word_edit_distance(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    previous = list(range(len(hypothesis) + 1))
    for i, ref_word in enumerate(reference, start=1):
        current = [i]
        for j, hyp_word in enumerate(hypothesis, start=1):
            substitution = previous[j - 1] + (ref_word != hyp_word)
            current.append(min(previous[j] + 1, current[j - 1] + 1, substitution))
        previous = current
    return previous[-1]


def wer(reference: str, hypothesis: str) -> float:
    """Word errors / reference words. An empty hypothesis counts every reference word as an error."""
    ref_words = normalize_text(reference).split()
    if not ref_words:
        raise ValueError("reference has no words after normalisation")
    hyp_words = normalize_text(hypothesis).split()
    return word_edit_distance(ref_words, hyp_words) / len(ref_words)
