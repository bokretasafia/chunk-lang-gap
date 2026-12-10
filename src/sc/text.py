"""Normalisation, sentence splitting and article-heading detection."""
from __future__ import annotations

import re
import unicodedata

_TATWEEL = "\u0640"
_AR_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670]")
_WS = re.compile(r"[ \t]+")
_NL = re.compile(r"\n{3,}")

_HEADING = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:Article|ARTICLE|المادة|البند)\s*[\(\[]?\s*([0-9\u0660-\u0669]+)\s*[\)\]]?",
    re.MULTILINE,
)
_MD_HEADING = re.compile(r"^\s*#{1,6}\s+\S", re.MULTILINE)


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = s.replace(_TATWEEL, "").replace("\u00a0", " ")
    s = _WS.sub(" ", s)
    s = _NL.sub("\n\n", s)
    return s.strip()


def match_norm(s: str) -> str:
    """Aggressive form used only for matching/eval, never for encoding."""
    s = normalize_text(s).lower()
    s = _AR_DIACRITICS.sub("", s)
    s = re.sub(r"[^\w\u0600-\u06FF]+", " ", s)
    return " ".join(s.split())


def split_sentences(text: str, hard_limit: int = 4000) -> list[str]:
    parts = re.split(r"(?<=[.!?\u061f\u06d4])\s+|\n{2,}", text)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        while len(p) > hard_limit:
            out.append(p[:hard_limit])
            p = p[hard_limit:]
        if p:
            out.append(p)
    return out


def article_label(line: str) -> str | None:
    m = _HEADING.match(line)
    return m.group(1) if m else None


def has_md_heading(text: str) -> bool:
    return bool(_MD_HEADING.search(text))
