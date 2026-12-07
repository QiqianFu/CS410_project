"""Text cleaning shared by indexing, display and querying."""
from __future__ import annotations

import html
import re

# Duplicate notices quote the linked question's title, which is often the query itself:
# keeping them would leak the relevance label into the indexed text.
_DUPLICATE_CUE = re.compile(r"possible duplicate|(?:unix\.)?stackexchange\.com/questions/\d+", re.I)
_NOTICE_HEAD = re.compile(r">?\s*\**\s*possible duplicates?\s*:?\s*\**\s*:?", re.I)
_QUESTION_URL = re.compile(r"\S*stackexchange\.com/questions/\S*", re.I)
_TAG = re.compile(r"<[^>]+>")
_SPACE = re.compile(r"\s+")
# Keep command/path tokens such as `/etc/fstab`, `ls-la`, `python3.12` or `c++` together.
_TOKEN = re.compile(r"[a-z0-9_]+(?:[.+/\-][a-z0-9_]+)*")
_WORD = re.compile(r"[a-z0-9_]+")
_MAX_TITLE_WORDS = 40

CLEAN, STRIPPED, TITLE_ONLY = "clean", "stripped", "title_only"


def strip_html(text: str) -> str:
    return html.unescape(_TAG.sub(" ", text))


def has_duplicate_cue(text: str) -> bool:
    return bool(_DUPLICATE_CUE.search(text))


def normalize_title(title: str) -> str:
    return _SPACE.sub(" ", title).strip().lower()


def strip_duplicate_notice(body: str, known_titles: set[str]) -> str | None:
    """Remove a "Possible Duplicate: > Title > Title" notice and question URLs from a body.

    Each quoted title runs straight into the next one or into the post, so the end of a
    title is found by the longest prefix that matches a known question title
    (`normalize_title` form). Returns None when a quoted title cannot be matched.
    """
    text = _SPACE.sub(" ", body)
    head = _NOTICE_HEAD.search(text)
    if head:
        before, rest = text[:head.start()], text[head.end():]
        while rest.lstrip().startswith(">"):
            rest = rest.lstrip()[1:].lstrip()
            words = rest.split(" ")
            for n in range(min(len(words), _MAX_TITLE_WORDS), 0, -1):
                if " ".join(words[:n]).lower() in known_titles:
                    rest = " ".join(words[n:])
                    break
            else:
                return None
        text = before + " " + rest
    return _QUESTION_URL.sub(" ", text).strip()


def search_text(doc: dict, known_titles: set[str] | None = None) -> tuple[str, str]:
    """Build the indexed text for a document. Returns (text, status).

    Status is CLEAN (no notice), STRIPPED (notice removed, body kept) or TITLE_ONLY
    (notice could not be delimited, so the whole body is dropped). Without
    `known_titles` every flagged body is dropped, the conservative pilot behaviour.
    """
    body = doc.get("text", "") or ""
    status = CLEAN
    if has_duplicate_cue(body):
        stripped = strip_duplicate_notice(body, known_titles) if known_titles else None
        body, status = (stripped, STRIPPED) if stripped is not None else ("", TITLE_ONLY)
    return (doc.get("title", "") + "\n" + strip_html(body)).strip(), status


def display_body(body: str, known_titles: set[str]) -> str:
    """Post body for display, without a leading "Possible Duplicate" notice.

    Display only: indexing uses `search_text`. When a quoted title cannot be matched, just
    the notice header and quote markers are removed, so no post text is hidden.
    """
    if not _NOTICE_HEAD.search(body):
        return body
    stripped = strip_duplicate_notice(body, known_titles)
    if stripped is not None:
        return stripped
    text = _SPACE.sub(" ", body)
    head = _NOTICE_HEAD.search(text)
    return (text[:head.start()] + " " + text[head.end():].lstrip(" >")).strip()


def snippet(text: str, limit: int = 300) -> str:
    """Single-line excerpt of a document body for display."""
    flat = _SPACE.sub(" ", strip_html(text)).strip()
    if len(flat) <= limit:
        return flat
    cut = flat[:limit].rsplit(" ", 1)[0]
    return cut + " …"


class Tokenizer:
    """Lowercasing regex tokenizer with optional stopword removal and Snowball stemming.

    With `split_compounds`, tokens like `/etc/fstab` or `apt-get` are split into their
    parts (`etc`, `fstab`), as Lucene's standard analyzer does.
    """

    def __init__(self, stopwords: bool = False, stem: bool = False, split_compounds: bool = False):
        self.stopwords = _load_stopwords() if stopwords else frozenset()
        self._stemmer = _load_stemmer() if stem else None
        self.split_compounds = split_compounds
        self._cache: dict[str, str] = {}

    def __call__(self, text: str) -> list[str]:
        pattern = _WORD if self.split_compounds else _TOKEN
        tokens = [t for t in pattern.findall(text.lower()) if t not in self.stopwords]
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
