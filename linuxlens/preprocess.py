"""Text cleaning shared by indexing, display and querying."""
from __future__ import annotations

import html
import re

# Duplicate notices link the answer post; keeping them would leak the label.
_DUPLICATE_CUE = re.compile(r"possible duplicate|(?:unix\.)?stackexchange\.com/questions/\d+", re.I)
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
# Keep command/path tokens such as `/etc/fstab`, `ls-la`, `python3.12` or `c++` together.
_TOKEN = re.compile(r"[a-z0-9_]+(?:[.+/\-][a-z0-9_]+)*")


def strip_html(text: str) -> str:
    return html.unescape(_TAG.sub(" ", text))


def has_duplicate_cue(text: str) -> bool:
    return bool(_DUPLICATE_CUE.search(text))


def search_text(doc: dict) -> tuple[str, bool]:
    """Build the indexed text for a document.

    Bodies containing a duplicate notice are dropped entirely (title only) because
    flattened notices have no dependable end delimiter. Returns (text, was_sanitized).
    """
    body = doc.get("text", "") or ""
    flagged = has_duplicate_cue(body)
    if flagged:
        body = ""
    return (doc.get("title", "") + "\n" + strip_html(body)).strip(), flagged


def snippet(text: str, limit: int = 300) -> str:
    """Single-line excerpt of a document body for display."""
    flat = _SPACE.sub(" ", strip_html(text)).strip()
    if len(flat) <= limit:
        return flat
    cut = flat[:limit].rsplit(" ", 1)[0]
    return cut + " …"


class Tokenizer:
    """Lowercasing regex tokenizer with optional stopword removal and Snowball stemming."""

    def __init__(self, stopwords: bool = False, stem: bool = False):
        self.stopwords = _load_stopwords() if stopwords else frozenset()
        self._stemmer = _load_stemmer() if stem else None
        self._cache: dict[str, str] = {}

    def __call__(self, text: str) -> list[str]:
        tokens = [t for t in _TOKEN.findall(text.lower()) if t not in self.stopwords]
        if self._stemmer is None:
            return tokens
        return [self._stem(t) for t in tokens]

    def _stem(self, token: str) -> str:
        # Command and path tokens are matched literally.
        if not token.isalpha():
            return token
        out = self._cache.get(token)
        if out is None:
            out = self._cache[token] = self._stemmer(token)
        return out


def _load_stopwords() -> frozenset[str]:
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return frozenset(ENGLISH_STOP_WORDS)


def _load_stemmer():
    import Stemmer  # PyStemmer: Snowball English stemmer in C

    return Stemmer.Stemmer("english").stemWord
