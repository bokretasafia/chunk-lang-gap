"""Run one (corpus, doc_lang, model) shard: chunk, embed, index, retrieve, score.

Writes results_<corpus>_<doclang>_<model>.parquet with one row per
(query, unit, size, overlap, query_lang).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .chunking import make_chunks
from .config import (MODELS, BUDGETS, CHAR_SIZES, OVERLAPS, TOKEN_SIZES, TOPK,
                     chunk_configs, experiment_version, split_of)
from .encoders import get_chunk_tokenizer, get_encoder
from .index import FlatIndex
from .metrics import query_metrics


def load_corpus(parquet: str, corpus: str, lang: str, with_title: bool = False) -> list[dict]:
    cols = ["doc_id", "corpus", "lang", "text"]
    if with_title:
        cols.append("title")
    df = pd.read_parquet(parquet, columns=cols)
    df = df[(df["corpus"] == corpus) & (df["lang"] == lang)]
    if df.empty:
        raise SystemExit(f"no docs for corpus={corpus} lang={lang} in {parquet}")
    return df.to_dict("records")


def load_queries(parquet: str, corpus: str, dev_frac: float) -> pd.DataFrame:
    df = pd.read_parquet(parquet)
    df = df[df["corpus"] == corpus].copy()
    keep = df["keep"].astype("boolean").fillna(True) if "keep" in df else True
    df = df[keep.astype(bool)]
    df = df[df["gold_doc_id"].notna()]
    df["split"] = [split_of(q, dev_frac) for q in df["qa_id"]]
    return df.reset_index(drop=True)


def evaluate_shard(corpus_parquet: str, qa_parquet: str, out_dir: str,
                   corpus: str, doc_lang: str, model: str,
                   units=("token", "char", "article"),
                   token_sizes=TOKEN_SIZES, char_sizes=CHAR_SIZES, overlaps=OVERLAPS,
                   device: str = "cuda", fake: bool = False, max_queries: int | None = None,
                   topk: int = TOPK, budgets=BUDGETS, dev_frac: float = 0.2,
                   prepend_title: bool = False, probe: bool = False) -> str:
    t_start = time.time()
    docs = load_corpus(corpus_parquet, corpus, doc_lang, with_title=prepend_title)
    titles = {d["doc_id"]: str(d.get("title") or "").strip() for d in docs} if prepend_title else {}
    qa = load_queries(qa_parquet, corpus, dev_frac)
    if max_queries:
        qa = qa.groupby("split", group_keys=False, sort=False).head(max_queries)

    enc = get_encoder(model, device=device, fake=fake)
    chunk_tok = get_chunk_tokenizer(fake)
    qcols = {"ar": "question_ar", "en": "question_en"}
    qvecs, qmask = {}, {}
    for ql, col in qcols.items():
        if col not in qa:
            qmask[ql] = np.zeros(len(qa), dtype=bool)
            continue
        texts = qa[col].fillna("").astype(str).tolist()
        qmask[ql] = np.array([bool(t.strip()) for t in texts])
        qvecs[ql] = enc.encode(texts, "query") if qmask[ql].any() else None

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out_root = Path(out_dir) / "probe" if probe else Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    timings: list[dict] = []

    for cfg in chunk_configs(units, token_sizes, char_sizes, overlaps):
        t0 = time.time()
        chunks = []
        for d in docs:
            chunks.extend(make_chunks(d, cfg["unit"], cfg["size"], cfg["overlap"], chunk_tok))
        if not chunks:
            continue
        doc_ids = np.array([c.doc_id for c in chunks], dtype=object)
        arts = np.array([c.article for c in chunks], dtype=object)
        ntok = np.array([c.n_tokens for c in chunks], dtype=np.int32)

        texts = [c.text for c in chunks]
        if prepend_title:
            texts = [f"{titles[c.doc_id]}\n{t}" if titles.get(c.doc_id) else t
                     for c, t in zip(chunks, texts)]
        mat = enc.encode(texts, "passage")
        idx = FlatIndex(mat.shape[1])
        idx.build(mat)

        for ql in ("ar", "en"):
            mask = qmask[ql]
            if qvecs.get(ql) is None or not mask.any():
                continue
            sub = qa[mask]
            scores, neigh = idx.search(qvecs[ql][mask], topk)
            for j, (_, r) in enumerate(sub.iterrows()):
                # article labels are only comparable inside one language
                same_lang = ("gold_lang" in r and r["gold_lang"] == doc_lang)
                gold_art = r["gold_article"] if same_lang and "gold_article" in r and pd.notna(r["gold_article"]) else None
                m = query_metrics(doc_ids, ntok, arts, scores[j], neigh[j],
                                  r["gold_doc_id"], gold_art, budgets=budgets)
                rows.append(dict(
                    qa_id=r["qa_id"], split=r["split"], corpus=corpus, query_lang=ql,
                    gold_doc=r["gold_doc_id"],
                    doc_lang=doc_lang, model=model, unit=cfg["unit"],
                    size=cfg["size"], overlap=cfg["overlap"],
                    n_docs=len(docs), n_chunks=len(chunks), **m,
                ))
        timings.append(dict(**cfg, n_chunks=len(chunks), secs=round(time.time() - t0, 1)))
        print(f"[{corpus}/{doc_lang}/{model}] {cfg['unit']} size={cfg['size']} ov={cfg['overlap']} "
              f"chunks={len(chunks)} {time.time() - t0:.0f}s", flush=True)

    out = out_root / f"results_{corpus}_{doc_lang}_{model}.parquet"
    df = pd.DataFrame(rows)
    df["exp"] = experiment_version()
    df.to_parquet(out, index=False)
    meta = dict(corpus=corpus, doc_lang=doc_lang, model=model, n_docs=len(docs),
                n_queries=int(len(qa)), prepend_title=prepend_title, timings=timings,
                total_secs=round(time.time() - t_start, 1))
    (out_root / f"meta_{corpus}_{doc_lang}_{model}.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out} rows={len(df)} in {time.time() - t_start:.0f}s", flush=True)
    return str(out)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--corpus-parquet", required=True)
    p.add_argument("--qa-parquet", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--corpus", required=True, choices=["legal", "travel"])
    p.add_argument("--doc-lang", required=True, choices=["ar", "en"])
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--units", default="token,char,article")
    p.add_argument("--token-sizes", default=",".join(map(str, TOKEN_SIZES)))
    p.add_argument("--char-sizes", default=",".join(map(str, CHAR_SIZES)))
    p.add_argument("--overlaps", default=",".join(map(str, OVERLAPS)))
    p.add_argument("--device", default="cuda")
    p.add_argument("--fake-encoder", action="store_true")
    p.add_argument("--max-queries", type=int, default=None)
    p.add_argument("--prepend-title", action="store_true",
                   help="embed chunks as 'title\\ntext' (ablations go to out-dir/probe/)")
    p.add_argument("--probe", action="store_true",
                   help="write to out-dir/probe/ so reanalysis globs stay clean")
    a = p.parse_args(argv)

    evaluate_shard(
        a.corpus_parquet, a.qa_parquet, a.out_dir, a.corpus, a.doc_lang, a.model,
        units=tuple(a.units.split(",")),
        token_sizes=tuple(int(x) for x in a.token_sizes.split(",")),
        char_sizes=tuple(int(x) for x in a.char_sizes.split(",")),
        overlaps=tuple(float(x) for x in a.overlaps.split(",")),
        device=a.device, fake=a.fake_encoder, max_queries=a.max_queries,
        prepend_title=a.prepend_title, probe=a.probe,
    )


if __name__ == "__main__":
    sys.exit(main())
