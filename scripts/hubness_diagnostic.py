"""Hubness / failure diagnostic for ONE retrieval cell.

Purpose: explain the e5-large "English query -> Arabic docs" collapse at token-128
(hit@10 0.544 but hit@20 0.849 in your results, i.e. the gold law sits at ranks 11-20).
This script rebuilds that exact index and shows WHICH chunks occupy the top ranks.

Put it in ~/chunk-lang-gap/scripts/ and run from $HOME (needs the real encoder + GPU):

  export PYTHONPATH=~/chunk-lang-gap/src
  python ~/chunk-lang-gap/scripts/hubness_diagnostic.py \
      --corpus-parquet ~/data/frozen/corpus.parquet \
      --qa-parquet ~/data/frozen/qa.parquet \
      --out-dir ~/results/hubness_ar128 \
      --model e5-large --doc-lang ar --query-lang en \
      --unit token --size 128 --overlap 0.0 --split test

Run it twice more with --size 256 and --size 64 to compare. Add --prepend-title to
see what the title prefix changes. Smoke test without GPU/model:
  --fake-encoder --device cpu

Outputs (in --out-dir):
  summary.md     rank histogram, hub concentration, tiny-chunk share, block detection
  hubs.csv       most frequently retrieved chunks (N10 = number of queries with the chunk in top-10)
  failures.csv   per failing query: gold rank, top-3 retrieved docs and text heads
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sc.chunking import make_chunks
from sc.encoders import get_encoder
from sc.evalrun import load_corpus, load_queries
from sc.index import FlatIndex


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--corpus-parquet", required=True)
    p.add_argument("--qa-parquet", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--corpus", default="legal")
    p.add_argument("--model", default="e5-large", choices=["e5-large", "bge-m3"])
    p.add_argument("--doc-lang", default="ar", choices=["ar", "en"])
    p.add_argument("--query-lang", default="en", choices=["ar", "en"])
    p.add_argument("--unit", default="token", choices=["token", "char", "article"])
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--overlap", type=float, default=0.0)
    p.add_argument("--split", default="test", choices=["test", "dev", "all"])
    p.add_argument("--topk", type=int, default=50)
    p.add_argument("--tiny", type=int, default=32, help="chunks below this many tokens count as tiny")
    p.add_argument("--prepend-title", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--fake-encoder", action="store_true")
    a = p.parse_args(argv)

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    docs = load_corpus(a.corpus_parquet, a.corpus, a.doc_lang, with_title=a.prepend_title)
    titles = ({d["doc_id"]: str(d.get("title") or "").strip() for d in docs}
              if a.prepend_title else {})
    qa = load_queries(a.qa_parquet, a.corpus, 0.2)
    if a.split != "all":
        qa = qa[qa["split"] == a.split]
    col = {"ar": "question_ar", "en": "question_en"}[a.query_lang]
    qa = qa[qa[col].fillna("").astype(str).str.strip() != ""].reset_index(drop=True)

    enc = get_encoder(a.model, device=a.device, fake=a.fake_encoder)
    chunks = []
    for d in docs:
        chunks.extend(make_chunks(d, a.unit, a.size, a.overlap, enc.tokenizer))
    doc_ids = np.array([c.doc_id for c in chunks], dtype=object)
    ntok = np.array([c.n_tokens for c in chunks])
    texts = [c.text for c in chunks]
    emb_texts = ([f"{titles[c.doc_id]}\n{t}" if titles.get(c.doc_id) else t
                  for c, t in zip(chunks, texts)] if a.prepend_title else texts)

    idx = FlatIndex(enc.encode(emb_texts[:1], "passage").shape[1])
    idx.build(enc.encode(emb_texts, "passage"))
    qv = enc.encode(qa[col].astype(str).tolist(), "query")
    scores, neigh = idx.search(qv, a.topk)

    # --- gold rank per query -------------------------------------------------
    gold = qa["gold_doc_id"].to_numpy()
    ranks = np.full(len(qa), -1)
    for i in range(len(qa)):
        hit = np.flatnonzero(doc_ids[neigh[i]] == gold[i])
        ranks[i] = int(hit[0]) + 1 if hit.size else -1
    bins = [("1", lambda r: r == 1), ("2-5", lambda r: 2 <= r <= 5), ("6-10", lambda r: 6 <= r <= 10),
            ("11-20", lambda r: 11 <= r <= 20), ("21-50", lambda r: 21 <= r <= 50),
            (">50/not found", lambda r: r == -1 or r > 50)]
    hist = {name: float(np.mean([f(r) for r in ranks])) for name, f in bins}

    # --- hubness: how often each chunk lands in top-10 -----------------------
    top10 = neigh[:, :10]
    n10 = np.bincount(top10.ravel(), minlength=len(chunks))
    slots = top10.size
    order = np.argsort(-n10)
    hub_share_top20 = float(n10[order[:20]].sum() / slots)
    never = float(np.mean(n10 == 0))
    hubs = pd.DataFrame(dict(
        chunk=order[:200], N10=n10[order[:200]], doc_id=doc_ids[order[:200]],
        n_tokens=ntok[order[:200]],
        text_head=[texts[i][:200].replace("\n", " ") for i in order[:200]]))
    hubs.to_csv(out / "hubs.csv", index=False)

    # --- failures (gold not in top-10): who is in front? ---------------------
    fail = np.flatnonzero((ranks == -1) | (ranks > 10))
    rows, block_share, tiny_fail = [], [], []
    for i in fail:
        t10 = neigh[i, :10]
        ds = pd.Series(doc_ids[t10]).value_counts()
        block_share.append(ds.iloc[0] / 10.0)               # share of top-10 held by one doc
        tiny_fail.append(float(np.mean(ntok[t10] < a.tiny)))
        rows.append(dict(
            qa_id=qa.loc[i, "qa_id"], gold_doc=gold[i], gold_rank=ranks[i],
            n_distinct_docs_top10=len(ds), top_doc=ds.index[0], top_doc_share=ds.iloc[0] / 10.0,
            top1_doc=doc_ids[t10[0]], top1_tokens=int(ntok[t10[0]]),
            top1_N10=int(n10[t10[0]]), top1_text=texts[t10[0]][:160].replace("\n", " "),
            top2_text=texts[t10[1]][:160].replace("\n", " "),
            top3_text=texts[t10[2]][:160].replace("\n", " "),
            query=str(qa.loc[i, col])[:160]))
    pd.DataFrame(rows).to_csv(out / "failures.csv", index=False)
    ok = np.setdiff1d(np.arange(len(qa)), fail)
    tiny_ok = [float(np.mean(ntok[neigh[i, :10]] < a.tiny)) for i in ok]

    lines = [
        f"# Hubness diagnostic: {a.model} | docs={a.doc_lang} | queries={a.query_lang} | "
        f"{a.unit}-{a.size} ov={a.overlap} | split={a.split} | title={a.prepend_title}", "",
        f"- queries: {len(qa)}; chunks: {len(chunks)}; docs: {len(docs)}",
        f"- hit@10: {np.mean((ranks > 0) & (ranks <= 10)):.3f}; hit@20: {np.mean((ranks > 0) & (ranks <= 20)):.3f}",
        "", "## Rank of the gold law (fraction of queries)", "",
        "| rank | share |", "|---|---|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in hist.items()]
    lines += [
        "", "## Hubness (top-10 slots)", "",
        f"- the 20 most-retrieved chunks fill {hub_share_top20:.1%} of all top-10 slots "
        f"(uniform would be {20 / len(chunks):.2%})",
        f"- chunks never in any top-10: {never:.1%}",
        f"- Gini of top-10 occurrence counts: {gini(n10):.3f}",
        f"- most-retrieved chunk appears for {int(n10.max())} of {len(qa)} queries",
        "", "## Failing queries (gold not in top-10)", "",
        f"- count: {len(fail)}",
        f"- mean share of top-10 held by ONE document: "
        f"{np.mean(block_share) if block_share else float('nan'):.2f} "
        f"(a high value = a block of chunks from one law sits in front)",
        f"- share of tiny (<{a.tiny} tok) chunks in top-10: failures "
        f"{np.mean(tiny_fail) if tiny_fail else float('nan'):.3f} vs successes {np.mean(tiny_ok):.3f}",
        "", "Read hubs.csv first (what ARE the hub chunks?), then failures.csv (top1_text).",
        "Typical findings: headings/definitions/enacting clauses, boilerplate, one big code "
        "with many near-identical articles, or tail fragments left by hard splits.",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
