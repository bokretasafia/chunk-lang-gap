"""Sentence-aware chunkers: token windows, character windows, article/section units."""
from __future__ import annotations

import re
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


MIN_CHUNK_TOKENS = 16


def _balanced_ranges(n: int, max_size: int) -> list[tuple[int, int]]:
    """Split n items into the fewest pieces of <= max_size, as equal as possible."""
    if n <= max_size:
        return [(0, n)]
    k = -(-n // max_size)
    base, extra = divmod(n, k)
    out, i = [], 0
    for j in range(k):
        step = base + (1 if j < extra else 0)
        out.append((i, i + step))
        i += step
    return out


def _merge_tiny(chunks, tok, unit: str, min_tokens: int = MIN_CHUNK_TOKENS):
    """Drop punctuation-only chunks; merge chunks shorter than min_tokens into a neighbour."""
    keep = [c for c in chunks if re.search(r"\w", c.text)]
    if not keep:
        return keep
    forward = unit.startswith("article")

    def join(a, b, label):
        t = a.text + ("\n" if forward else " ") + b.text
        return Chunk(a.doc_id, a.lang, a.corpus, t, _token_len(tok, t), label)

    out = []
    if forward:                                   # label-only / heading-only -> next chunk
        pending = None
        for c in keep:
            if pending is not None:
                if pending.n_tokens + c.n_tokens <= TOKEN_CAP:
                    c = join(pending, c, c.article)
                else:
                    out.append(pending)
                pending = None
            if c.n_tokens < min_tokens:
                pending = c
            else:
                out.append(c)
        if pending is not None:
            if out and out[-1].n_tokens + pending.n_tokens <= TOKEN_CAP:
                out[-1] = join(out[-1], pending, out[-1].article)
            else:
                out.append(pending)
        return out
    for c in keep:                                # windows: tiny chunk -> previous chunk
        if out and c.n_tokens < min_tokens and out[-1].n_tokens + c.n_tokens <= TOKEN_CAP:
            out[-1] = join(out[-1], c, out[-1].article)
        else:
            out.append(c)
    if len(out) > 1 and out[0].n_tokens < min_tokens and out[0].n_tokens + out[1].n_tokens <= TOKEN_CAP:
        out[1] = join(out[0], out[1], out[1].article)
        out = out[1:]
    return out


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
        return [tok.decode(ids[a:b]) for a, b in _balanced_ranges(len(ids), max_tokens)]

    return _pack(sents, lambda s: _token_len(tok, s), max_tokens,
                 int(overlap * max_tokens), split_long)


def chunk_by_chars(text: str, tok, max_chars: int, overlap: float) -> list[str]:
    sents = split_sentences(normalize_text(text))

    def split_long(s: str) -> list[str]:
        return [s[a:b] for a, b in _balanced_ranges(len(s), max_chars)]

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
        for a, b in _balanced_ranges(len(ids), cap):
            out.append(tok.decode(ids[a:b]))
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


def _is_heading_only(body: str) -> bool:
    lines = [ln for ln in body.split("\n") if ln.strip()]
    return bool(lines) and all(ln.lstrip().startswith("#") for ln in lines)


def _merge_heading_only(blocks):
    """Attach heading-only blocks (chapter / part titles) to the block that follows,
    so they stop being tiny stand-alone chunks. The following block keeps its label."""
    out, carry = [], []
    for label, body in blocks:
        if _is_heading_only(body):
            carry.append(body)
            continue
        if carry:
            body = "\n".join(carry + [body])
            carry = []
        out.append((label, body))
    if carry:
        if out:
            out[-1] = (out[-1][0], out[-1][1] + "\n" + "\n".join(carry))
        else:
            out.append((None, "\n".join(carry)))
    return out


def chunk_by_article(text: str, tok, cap: int = ARTICLE_CAP,
                     merge_headings: bool = False) -> list[tuple[str, str | None]]:
    """Returns (chunk_text, article_label) pairs. Overlap is not applied to semantic units.

    Article numbers repeat within a decree (main law plus annexes), so labels are
    disambiguated with an occurrence suffix: "12", "12#2", ...
    """
    out: list[tuple[str, str | None]] = []
    seen: dict[str, int] = {}
    blocks = _merge_heading_only(_blocks(text)) if merge_headings else _blocks(text)
    for label, body in blocks:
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
    elif unit == "article_m":
        for t, lab in chunk_by_article(text, tok, size or ARTICLE_CAP, merge_headings=True):
            out.append(Chunk(doc_id, lang, corpus, t, _token_len(tok, t), lab))
    else:
        raise ValueError(f"unknown unit {unit!r}")
    return _merge_tiny(out, tok, unit)
