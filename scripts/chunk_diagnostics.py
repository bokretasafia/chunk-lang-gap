"""Chunk diagnostics for the size grid: sentence lengths, window token lengths,
hard sentence slices and fragment tails. No embedding needed.

  python scripts/chunk_diagnostics.py --corpus-parquet ~/data/frozen/corpus.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sc.chunking import TOKEN_CAP, _pack, make_chunks  # noqa: E402
from sc.config import chunk_configs  # noqa: E402
from sc.text import normalize_text, split_sentences  # noqa: E402


class FakeTok:
    def encode(self, s, add_special_tokens=False):
        return s.split()

    def decode(self, ids):
        return " ".join(ids)


def prep_docs(docs, tok):
    out = []
    for d in docs:
        text = normalize_text(d["text"])
        sents = split_sentences(text)
        toks = [len(tok.encode(s, add_special_tokens=False)) for s in sents]
        out.append(dict(doc_id=d["doc_id"], lang=d["lang"], text=text, sents=sents,
                        chars=[len(s) for s in sents], toks=toks))
    return out


def sentence_table(prepped: list[dict]) -> pd.DataFrame:
    rows = []
    for lang in ("ar", "en"):
        chars = np.concatenate([[c for c in p["chars"] if c > 0] for p in prepped if p["lang"] == lang])
        toks = np.concatenate([[t for t in p["toks"] if t > 0] for p in prepped if p["lang"] == lang])
        row = dict(lang=lang, n_docs=sum(p["lang"] == lang for p in prepped),
                   n_sents=len(chars),
                   chars_mean=chars.mean(), chars_median=np.median(chars),
                   chars_p90=np.percentile(chars, 90), chars_max=chars.max(),
                   tok_mean=toks.mean(), tok_median=np.median(toks),
                   tok_p90=np.percentile(toks, 90), tok_max=toks.max())
        for thr in (128, 256, 448):
            row[f"pct_sents_gt_{thr}tok"] = 100.0 * (toks > thr).mean()
        for thr in (480, 960, 1600):
            row[f"pct_sents_gt_{thr}char"] = 100.0 * (chars > thr).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def char_window_extra(prepped, size, overlap, tok):
    """Replicates chunk_by_chars packing to count long-sentence slices and
    windows that exceeded the encoder cap."""
    pieces = 0
    over = 0
    for p in prepped:
        def split_long(s, size=size):
            nonlocal pieces
            parts = [s[i:i + size] for i in range(0, len(s), size)]
            if len(parts) > 1:
                pieces += len(parts)
            return parts

        windows = _pack(p["sents"], len, size, int(overlap * size), split_long)
        over += sum(1 for w in windows
                    if len(tok.encode(w, add_special_tokens=False)) > TOKEN_CAP)
    return pieces, over


def config_table(prepped, tok, corpus: str) -> pd.DataFrame:
    rows = []
    for cfg in chunk_configs():
        unit, size, ov = cfg["unit"], cfg["size"], cfg["overlap"]
        for lang in ("ar", "en"):
            sub = [p for p in prepped if p["lang"] == lang]
            chunks = []
            for p in sub:
                d = dict(doc_id=p["doc_id"], lang=p["lang"], corpus=corpus, text=p["text"])
                chunks.extend(make_chunks(d, unit, size, ov, tok))
            ntok = np.array([c.n_tokens for c in chunks], dtype=float)
            nchar = np.array([len(c.text) for c in chunks], dtype=float)
            row = dict(lang=lang, unit=unit, size=size, overlap=ov,
                       n_chunks=len(chunks), chunks_per_doc=len(chunks) / len(sub),
                       tok_mean=ntok.mean(), tok_p10=np.percentile(ntok, 10),
                       tok_median=np.median(ntok), tok_p90=np.percentile(ntok, 90),
                       tok_max=ntok.max(), chars_mean=nchar.mean(),
                       pct_tiny=100.0 * (ntok < 16).mean(),
                       pct_lt_32=100.0 * (ntok < 32).mean())
            if unit == "char":
                pieces, over = char_window_extra(sub, size, ov, tok)
                row["raw_slice_pieces"] = pieces
                row["windows_over_cap"] = over
            elif unit == "token":
                row["raw_slice_pieces"] = int(sum(
                    sum(t > size for t in p["toks"]) for p in sub))
            else:
                row["raw_slice_pieces"] = int(sum(
                    sum(t > size for t in p["toks"]) for p in sub))
            rows.append(row)
    return pd.DataFrame(rows)


def _table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--corpus-parquet", required=True)
    p.add_argument("--corpus", default="legal")
    p.add_argument("--out-dir", default=str(Path.home() / "results" / "reanalysis"))
    p.add_argument("--tokenizer-model", default="intfloat/multilingual-e5-large")
    p.add_argument("--fake-tokenizer", action="store_true")
    a = p.parse_args(argv)

    df = pd.read_parquet(a.corpus_parquet, columns=["doc_id", "corpus", "lang", "text"])
    df = df[df["corpus"] == a.corpus]
    docs = df[["doc_id", "lang", "text"]].to_dict("records")
    if not docs:
        raise SystemExit("no docs")

    if a.fake_tokenizer:
        tok = FakeTok()
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer_model)
    print(f"docs={len(docs)} tokenizer={'fake' if a.fake_tokenizer else a.tokenizer_model}")

    prepped = prep_docs(docs, tok)
    sents = sentence_table(prepped)
    configs = config_table(prepped, tok, a.corpus)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sents.to_csv(out / "chunk_diag_sentences.csv", index=False)
    configs.to_csv(out / "chunk_diag_configs.csv", index=False)
    lines = ["# Chunk diagnostics", "",
             f"- docs: {len(docs)} ({a.corpus})",
             f"- tokenizer: {'fake' if a.fake_tokenizer else a.tokenizer_model}",
             f"- encoder cap (re-split threshold): {TOKEN_CAP} tokens", "",
             "## Sentence lengths per language", "",
             _table(sents.round(2)), "",
             "## Chunk statistics per config", "",
             _table(configs.round(2)), ""]
    text = "\n".join(lines)
    (out / "chunk_diagnostics.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
