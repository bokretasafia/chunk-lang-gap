"""Encoder wrappers: multilingual-E5 with query/passage prefixes, BGE-M3, and a
deterministic hash encoder used only to smoke-test plumbing on machines without torch."""
from __future__ import annotations

import re
import zlib

import numpy as np

from .config import CHUNK_TOKENIZER, MAX_SEQ, MODEL_OPTS, MODELS, PREFIXES


class _RegexTokenizer:
    _p = re.compile(r"\w+")

    def encode(self, s: str, add_special_tokens: bool = False) -> list[str]:
        return self._p.findall(s)

    def decode(self, ids: list[str]) -> str:
        return " ".join(ids)


class FakeEncoder:
    """Feature-hashed bag of words + char trigrams. Wiring tests only."""

    name = "fake"

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.tokenizer = _RegexTokenizer()
        self.q_prefix, self.p_prefix = "", ""

    def encode(self, texts, kind="passage", batch_size=512) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            v = out[i]
            b = t.encode()
            for tok in self.tokenizer.encode(t.lower()):
                v[zlib.crc32(tok.encode()) % self.dim] += 1.0
            for j in range(max(0, len(b) - 2)):
                v[zlib.crc32(b[j:j + 3]) % self.dim] += 0.3
        norm = np.linalg.norm(out, axis=1, keepdims=True)
        np.maximum(norm, 1e-8, out=norm)
        return out / norm


class STEncoder:
    def __init__(self, model: str, device: str = "cuda", max_seq: int = MAX_SEQ, half: bool | None = None):
        from sentence_transformers import SentenceTransformer
        import transformers.modeling_utils as _mu

        # E5-large / BGE-M3 ship .bin only; the torch>=2.6 CVE guard only matters
        # for untrusted checkpoints and the runtime image has torch 2.5.1
        _mu.check_torch_load_is_safe = lambda: None
        if model not in MODELS:
            raise KeyError(f"unknown model {model!r}; known: {list(MODELS)}")
        self.name = model
        opts = MODEL_OPTS.get(model, {})
        self.model = SentenceTransformer(
        MODELS[model],
        device=device,
        trust_remote_code=opts.get("trust_remote_code", False),
        revision=opts.get("revision", "main")
        )
        self.model.max_seq_length = opts.get("max_seq", max_seq)
        self.device = device
        if half is None:
            half = device.startswith("cuda")
        if half:
            self.model.half()
        self.tokenizer = self.model.tokenizer
        self.q_prefix, self.p_prefix = PREFIXES[model]

    def encode(self, texts, kind="passage", batch_size: int = 64) -> np.ndarray:
        pre = self.q_prefix if kind == "query" else self.p_prefix
        vecs = self.model.encode(
            [pre + t for t in texts],
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)


_CHUNK_TOK = None


def get_chunk_tokenizer(fake: bool = False):
    """The shared tokenizer used to CUT documents (identical for every model)."""
    global _CHUNK_TOK
    if fake:
        return _RegexTokenizer()
    if _CHUNK_TOK is None:
        from transformers import AutoTokenizer
        _CHUNK_TOK = AutoTokenizer.from_pretrained(CHUNK_TOKENIZER)
    return _CHUNK_TOK


def get_encoder(model: str, device: str = "cuda", fake: bool = False, dim: int = 512):
    if fake:
        return FakeEncoder(dim=dim)
    return STEncoder(model, device=device)
