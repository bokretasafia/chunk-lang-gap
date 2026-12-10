"""Sentence-aware chunkers: token windows, character windows, article/section units."""
from __future__ import annotations

from dataclasses import dataclass

from .config import ARTICLE_CAP, MAX_SEQ
from .text import article_label, normalize_text, split_sentences

TOKEN_CAP = MAX_SEQ - 8


@dataclass
class Chunk:
    doc_id: str
    lang: str
    corpus: str
    text: str
    n_tokens: int
    article: str | None = None


def _pack(sents, size_of, max_size, overlap_size, split_long):
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_sz = 0

    def flush():
        nonlocal cur, cur_sz
        if cur:
            chunks.append(cur)
        cur, cur_sz = [], 0

    for s in sents:
        sz = size_of(s)
        if sz == 0:
            continue
        if sz > max_size:
            flush()
            for piece in split_long(s):
                if piece.strip():
                    chunks.append([piece])
            continue
        if cur and cur_sz + sz > max_size:
            flush()
        cur.append(s)
        cur_sz += sz
    flush()

    if overlap_size <= 0 or len(chunks) < 2:
        return [" ".join(c) for c in chunks]

    out: list[str] = []
    for i, c in enumerate(chunks):
        pre: list[str] = []
        acc = 0
        if i > 0:
            for s in reversed(chunks[i - 1]):
                l = size_of(s)
                if acc + l > overlap_size:
                    break
                pre.append(s)
                acc += l
            pre.reverse()
        out.append(" ".join(pre + c))
    return out


def _token_len(tok, s: str) -> int:
    return len(tok.encode(s, add_special_tokens=False))


def chunk_by_tokens(text: str, tok, max_tokens: int, overlap: float) -> list[str]:
    sents = split_sentences(normalize_text(text))

    def split_long(s: str) -> list[str]:
        ids = tok.encode(s, add_special_tokens=False)
        return [tok.decode(ids[i:i + max_tokens]) for i in range(0, len(ids), max_tokens)]

    return _pack(sents, lambda s: _token_len(tok, s), max_tokens,
                 int(overlap * max_tokens), split_long)


def chunk_by_chars(text: str, tok, max_chars: int, overlap: float) -> list[str]:
    sents = split_sentences(normalize_text(text))

    def split_long(s: str) -> list[str]:
        return [s[i:i + max_chars] for i in range(0, len(s), max_chars)]

    texts = _pack(sents, len, max_chars, int(overlap * max_chars), split_long)
    # a character window can still exceed the encoder's limit for Arabic
    return _enforce_token_cap(texts, tok, TOKEN_CAP)


def _enforce_token_cap(texts: list[str], tok, cap: int) -> list[str]:
    out: list[str] = []
    for t in texts:
        n = _token_len(tok, t)
        if n <= cap:
            out.append(t)
            continue
        ids = tok.encode(t, add_special_tokens=False)
        for i in range(0, len(ids), cap):
            out.append(tok.decode(ids[i:i + cap]))
    return out


def _blocks(text: str) -> list[tuple[str | None, str]]:
    lines = normalize_text(text).split("\n")
    blocks: list[tuple[str | None, str]] = []
    cur: list[str] = []
    label: str | None = None

    def flush():
        nonlocal cur
        body = "\n".join(cur).strip()
        if body:
            blocks.append((label, body))
        cur = []

    for line in lines:
        lab = article_label(line)
        if lab is None and line.lstrip().startswith("#"):
            lab = line.lstrip("# ").strip()[:80] or None
        if lab is not None:
            flush()
            label = lab
            cur = [line]
        else:
            cur.append(line)
    flush()
    return blocks or [(None, normalize_text(text))]


def chunk_by_article(text: str, tok, cap: int = ARTICLE_CAP) -> list[tuple[str, str | None]]:
    """Returns (chunk_text, article_label) pairs. Overlap is not applied to semantic units.

    Article numbers repeat within a decree (main law plus annexes), so labels are
    disambiguated with an occurrence suffix: "12", "12#2", ...
    """
    out: list[tuple[str, str | None]] = []
    seen: dict[str, int] = {}
    for label, body in _blocks(text):
        if label is not None:
            n = seen.get(label, 0) + 1
            seen[label] = n
            if n > 1:
                label = f"{label}#{n}"
        if _token_len(tok, body) <= cap:
            out.append((body, label))
            continue
        for piece in chunk_by_tokens(body, tok, cap, 0.0):
            out.append((piece, label))
    return out


def make_chunks(doc: dict, unit: str, size: int, overlap: float, tok) -> list[Chunk]:
    doc_id, lang, corpus, text = doc["doc_id"], doc["lang"], doc["corpus"], doc["text"]
    out: list[Chunk] = []
    if unit == "token":
        for t in chunk_by_tokens(text, tok, size, overlap):
            out.append(Chunk(doc_id, lang, corpus, t, _token_len(tok, t)))
    elif unit == "char":
        for t in chunk_by_chars(text, tok, size, overlap):
            out.append(Chunk(doc_id, lang, corpus, t, _token_len(tok, t)))
    elif unit == "article":
        for t, lab in chunk_by_article(text, tok, size or ARTICLE_CAP):
            out.append(Chunk(doc_id, lang, corpus, t, _token_len(tok, t), lab))
    else:
        raise ValueError(f"unknown unit {unit!r}")
    return out
