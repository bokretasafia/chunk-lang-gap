"""Merge scraped AR/EN law texts into the frozen corpus used by the pipeline.

Keeps only laws that exist in both languages, and reports how well the
scraped text of the released language agrees with the released text.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ..text import match_norm

LANG = {"arabic": "ar", "english": "en", "ar": "ar", "en": "en"}


def jaccard(a: str, b: str) -> float:
    ta, tb = set(match_norm(a).split()), set(match_norm(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--released", required=True, help="released legal_corpus.parquet")
    p.add_argument("--scraped", required=True, help="jsonl from scrape_legal.py")
    p.add_argument("--out", required=True)
    p.add_argument("--min-chars", type=int, default=500)
    a = p.parse_args(argv)

    rel = pd.read_parquet(a.released)
    rel["lang"] = rel["language"].map(LANG)
    rel_by = {(r.law_id, r.lang): r.content for r in rel.itertuples()}

    rows = []
    for line in Path(a.scraped).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    sc = pd.DataFrame(rows)
    sc = sc[sc["chars"] >= a.min_chars]

    by_law: dict[str, dict[str, dict]] = {}
    for r in sc.itertuples():
        by_law.setdefault(r.law_id, {})[r.lang] = dict(title=r.title, text=r.text,
                                                       n_articles=r.n_articles)

    out, checks = [], []
    for law_id, langs in by_law.items():
        if "ar" not in langs or "en" not in langs:
            continue
        for lg in ("ar", "en"):
            out.append(dict(doc_id=f"legal:{law_id}", corpus="legal", lang=lg,
                            title=langs[lg]["title"], text=langs[lg]["text"],
                            n_articles=langs[lg]["n_articles"]))
        for lg in ("ar", "en"):
            if (law_id, lg) in rel_by:
                checks.append(dict(law_id=law_id, lang=lg,
                                   jaccard=jaccard(langs[lg]["text"], rel_by[(law_id, lg)])))

    df = pd.DataFrame(out).drop_duplicates(subset=["doc_id", "lang"])
    df.to_parquet(a.out, index=False)
    chk = pd.DataFrame(checks)
    if not chk.empty:
        chk.to_csv(Path(a.out).with_name("extraction_check.csv"), index=False)
    print(f"parallel laws: {len({r['doc_id'] for r in out})} | docs: {len(df)}")
    if not chk.empty:
        print("extraction agreement (token Jaccard vs released text):")
        print(chk.groupby("lang")["jaccard"].describe()[["count", "25%", "50%", "75%"]])
    missing = len(set(rel['law_id'])) - len({r['doc_id'].split(':')[1] for r in out})
    print(f"laws still missing one language: {missing}")


if __name__ == "__main__":
    main()
