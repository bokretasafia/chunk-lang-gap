"""Assign each released benchmark answer to its source document (and article) with
LaBSE, which is deliberately not one of the models under test.

The released benchmarks carry no document ids and their answers are paraphrases
(~1% verbatim overlap), so exact matching cannot recover the gold document.
Candidates are restricted to documents in the released supporting language,
then ranked by the best window-level cosine. Low-margin items are dropped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ..chunking import chunk_by_article
from ..config import MAX_SEQ

LANG = {"arabic": "ar", "english": "en"}


def _embed(model, texts, batch=64):
    vecs = model.encode(texts, batch_size=batch, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=True)
    return np.asarray(vecs, dtype=np.float32)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True, help="frozen corpus.parquet")
    p.add_argument("--released", default=None,
                   help="released legal_corpus.parquet: rank candidates over all its "
                        "laws, so items whose law never made it into the paired corpus "
                        "cannot masquerade as correct matches")
    p.add_argument("--benchmark", required=True, action="append",
                   help="released benchmark parquet (repeatable)")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="sentence-transformers/LaBSE")
    p.add_argument("--device", default="cuda")
    p.add_argument("--window-tokens", type=int, default=256)
    p.add_argument("--min-score", type=float, default=0.30)
    p.add_argument("--min-margin", type=float, default=0.05)
    a = p.parse_args(argv)

    from sentence_transformers import SentenceTransformer

    corpus = pd.read_parquet(a.corpus)
    if a.released:
        pool = pd.read_parquet(a.released)
        pool["lang"] = pool["language"].map(LANG)
        pool = pool.dropna(subset=["lang"])
        pool = pd.DataFrame(dict(doc_id="legal:" + pool["law_id"].astype(str),
                                 lang=pool["lang"], text=pool["content"]))
    else:
        pool = corpus
    paired = set(corpus["doc_id"])
    model = SentenceTransformer(a.model, device=a.device)
    model.max_seq_length = MAX_SEQ
    tok = model.tokenizer

    windows, wmeta = [], []
    for r in pool.itertuples():
        for text, lab in chunk_by_article(r.text, tok, a.window_tokens):
            windows.append(text)
            wmeta.append((r.doc_id, r.lang, lab))
    wmeta_df = pd.DataFrame(wmeta, columns=["doc_id", "lang", "article"])
    print(f"{len(windows)} windows over {pool['doc_id'].nunique()} docs")
    wemb = _embed(model, windows)

    rows, audit = [], []
    for bench_path in a.benchmark:
        bench = pd.read_parquet(bench_path).reset_index(drop=True)
        corpus_name = "legal" if "legal" in Path(bench_path).stem else "travel"
        bench["gold_lang"] = bench["supporting_document_language"].map(LANG)
        bench["q_lang"] = bench["user_language"].map(LANG)
        bench = bench.dropna(subset=["gold_lang", "q_lang"])

        for lang, grp in bench.groupby("gold_lang"):
            idx = np.flatnonzero((wmeta_df["lang"] == lang).to_numpy())
            if idx.size == 0:
                print(f"{corpus_name}/{lang}: no candidate docs, skipping {len(grp)} items")
                continue
            W = wemb[idx]
            win_doc = wmeta_df["doc_id"].to_numpy()[idx]
            win_art = wmeta_df["article"].to_numpy()[idx]
            doc_labels, doc_codes = np.unique(win_doc, return_inverse=True)

            ans = _embed(model, grp["answer"].astype(str).tolist())
            sims = ans @ W.T

            for qi, (orig_idx, r) in enumerate(grp.iterrows()):
                s = sims[qi]
                doc_max = np.full(len(doc_labels), -np.inf)
                np.maximum.at(doc_max, doc_codes, s)
                order = np.argsort(-doc_max)[:2]
                top1_doc = doc_labels[order[0]]
                top1 = float(doc_max[order[0]])
                top2 = float(doc_max[order[1]]) if len(order) > 1 else 0.0
                margin = top1 - top2
                local = np.argmax(np.where(doc_codes == order[0], s, -np.inf))
                qa_id = f"{corpus_name}:{orig_idx:05d}"
                keep = bool(top1 >= a.min_score and margin >= a.min_margin
                            and top1_doc in paired)
                rows.append(dict(
                    qa_id=qa_id, corpus=corpus_name, answer=r["answer"],
                    question=r["question"], question_lang=r["q_lang"],
                    gold_doc_id=top1_doc, gold_lang=lang,
                    gold_article=win_art[local],
                    top1_score=top1, top2_score=top2, margin=margin, keep=keep,
                ))
                audit.append(dict(
                    qa_id=qa_id, keep=keep, top1_doc=top1_doc,
                    top1_score=round(top1, 4),
                    top2_doc=doc_labels[order[1]] if len(order) > 1 else None,
                    top2_score=round(top2, 4), margin=round(margin, 4),
                    question=str(r["question"])[:160],
                ))

    df = pd.DataFrame(rows)
    df["question_ar"] = np.where(df["question_lang"] == "ar", df["question"], "")
    df["question_en"] = np.where(df["question_lang"] == "en", df["question"], "")
    df.to_parquet(a.out, index=False)
    pd.DataFrame(audit).to_csv(Path(a.out).with_name("label_audit.csv"), index=False)

    in_paired = df["gold_doc_id"].isin(paired)
    print(f"top-1 law in paired set: {in_paired.mean():.1%} "
          f"(paired {len(paired)} of {pool['doc_id'].nunique()} laws)")
    print(df.groupby("corpus").agg(n=("qa_id", "size"), kept=("keep", "sum")))
    print(df.groupby(["corpus", "gold_lang"])["margin"].describe()[["count", "25%", "50%", "75%"]])
    print(f"wrote {a.out}; kept {df['keep'].mean():.1%}")


if __name__ == "__main__":
    main()
