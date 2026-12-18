"""Experiment grid, split hashing and shared constants."""
from __future__ import annotations

import hashlib
import json

TOKEN_SIZES = (64, 128, 256, 448)
CHAR_SIZES = (240, 480, 960, 1600)
OVERLAPS = (0.0, 0.2)
ARTICLE_CAP = 448
MAX_SEQ = 512
TOPK = 50
BUDGETS = (512, 2000)

MODELS = {
    "e5-large": "intfloat/multilingual-e5-large",
    "bge-m3": "BAAI/bge-m3",
    "e5-base": "intfloat/multilingual-e5-base",
    "gte-multi": "Alibaba-NLP/gte-multilingual-base",
    "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B",
    "qwen3-4b": "Qwen/Qwen3-Embedding-4B",
}
# every document is cut with this ONE tokenizer, whatever model embeds the chunks
CHUNK_TOKENIZER = "intfloat/multilingual-e5-large"
# per-model loading options (max_seq must exceed the longest chunk in THAT model's tokens)
MODEL_OPTS = {
    "gte-multi": dict(
        trust_remote_code=True,
        revision="9bbca17",
        max_seq=1024
    ),
    "qwen3-0.6b": dict(max_seq=2048),
    "qwen3-4b": dict(max_seq=2048),
}
PREFIXES = {
    "e5-large": ("query: ", "passage: "),
    "bge-m3": ("", ""),
    "e5-base": ("query: ", "passage: "),
    "gte-multi": ("", ""),
    "qwen3-0.6b": ("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ", ""),
    "qwen3-4b": ("Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ", ""),
}

CORPORA = ("legal", "travel")
DOC_LANGS = ("ar", "en")


def split_of(qa_id: str, dev_frac: float = 0.2) -> str:
    h = int(hashlib.sha1(str(qa_id).encode()).hexdigest()[:8], 16) % 10_000
    return "dev" if h < dev_frac * 10_000 else "test"


def experiment_version() -> str:
    blob = json.dumps(
        dict(TOKEN_SIZES=TOKEN_SIZES, CHAR_SIZES=CHAR_SIZES, OVERLAPS=OVERLAPS,
             ARTICLE_CAP=ARTICLE_CAP, MAX_SEQ=MAX_SEQ, MODELS=MODELS),
        sort_keys=True,
    )
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def shard_specs(corpora=CORPORA, doc_langs=DOC_LANGS, models=tuple(MODELS)) -> list[dict]:
    return [
        dict(corpus=c, doc_lang=d, model=m)
        for c in corpora
        for d in doc_langs
        for m in models
    ]


def chunk_configs(units=("token", "char", "article"), token_sizes=TOKEN_SIZES,
                  char_sizes=CHAR_SIZES, overlaps=OVERLAPS) -> list[dict]:
    """Yield one dict per (unit, size, overlap) setting."""
    out = []
    for u in units:
        if u == "token":
            for s in token_sizes:
                for ov in overlaps:
                    out.append(dict(unit=u, size=int(s), overlap=float(ov), max_tokens=int(s)))
        elif u == "char":
            for s in char_sizes:
                for ov in overlaps:
                    out.append(dict(unit=u, size=int(s), overlap=float(ov), max_tokens=int(s)))
        elif u in ("article", "article_m"):
            out.append(dict(unit=u, size=ARTICLE_CAP, overlap=0.0, max_tokens=ARTICLE_CAP))
        else:
            raise ValueError(f"unknown unit {u!r}")
    return out
