"""Sample kept gold labels for human audit.

Writes audit.html (review page, items ordered by a lexical plausibility score so
suspicious ones come first) and audit.csv (same rows plus an empty verdict
column). Reviewers mark verdict 1/0 per item; the keep-rate of the sample
estimates the gold-label precision.
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd

from sc.text import article_label, match_norm


def article_snippet(text: str, label: str, max_chars: int = 1500) -> str:
    lines = str(text).splitlines()
    start = next((i for i, ln in enumerate(lines) if article_label(ln) == label), None)
    if start is None:
        return ""
    out = [lines[start]]
    for ln in lines[start + 1:]:
        if article_label(ln) is not None:
            break
        out.append(ln)
    return "\n".join(out).strip()[:max_chars]


def containment(answer: str, snippet: str) -> float:
    a = set(match_norm(answer).split())
    s = set(match_norm(snippet).split())
    return len(a & s) / len(a) if a else 0.0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--qa", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--out", required=True, help="prefix; writes .html and .csv")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--seed", type=int, default=13)
    a = p.parse_args(argv)

    qa = pd.read_parquet(a.qa)
    qa = qa[qa["keep"]].reset_index(drop=True)
    corpus = pd.read_parquet(a.corpus)
    texts = {(r.doc_id, r.lang): r.text for r in corpus.itertuples()}
    titles = {(r.doc_id, r.lang): r.title for r in corpus.itertuples()}

    per_lang = a.n // 2
    picks = []
    for lang in ("ar", "en"):
        grp = qa[qa["gold_lang"] == lang]
        k = min(per_lang, len(grp))
        picks.append(grp.sample(n=k, random_state=a.seed))
    sample = pd.concat(picks).reset_index(drop=True)

    rows = []
    for r in sample.itertuples():
        snip = article_snippet(texts.get((r.gold_doc_id, r.gold_lang), ""), r.gold_article)
        rows.append(dict(
            qa_id=r.qa_id, gold_doc_id=r.gold_doc_id, gold_lang=r.gold_lang,
            gold_article=r.gold_article,
            title=titles.get((r.gold_doc_id, r.gold_lang), ""),
            question=r.question, question_lang=r.question_lang, answer=r.answer,
            top1_score=round(float(r.top1_score), 4), margin=round(float(r.margin), 4),
            containment=round(containment(str(r.answer), snip), 3),
            snippet=snip, verdict="",
        ))
    df = pd.DataFrame(rows).sort_values("containment").reset_index(drop=True)

    csv_path = Path(a.out).with_suffix(".csv")
    df.to_csv(csv_path, index=False)

    cards = []
    for i, r in df.iterrows():
        cards.append(f"""
<div class="card{' low' if r.containment < 0.3 else ''}">
  <div class="meta">#{i + 1} &middot; {r.qa_id} &middot; gold {r.gold_doc_id} art {r.gold_article}
    &middot; score {r.top1_score} &middot; margin {r.margin} &middot; overlap {r.containment}</div>
  <p class="q" dir="auto"><b>Q ({r.question_lang}):</b> {html.escape(str(r.question))}</p>
  <p class="a" dir="auto"><b>A:</b> {html.escape(str(r.answer))}</p>
  <details><summary>{html.escape(str(r.title))} &mdash; {html.escape(str(r.gold_doc_id))}</summary>
  <pre dir="auto">{html.escape(str(r.snippet))}</pre></details>
</div>""")
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Gold label audit ({len(df)} items)</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:980px;margin:2em auto;padding:0 1em}}
.card{{border:1px solid #ccc;border-radius:8px;padding:.8em 1em;margin:.8em 0}}
.card.low{{border-color:#c00;background:#fff5f5}}
.meta{{color:#666;font-size:.85em}} pre{{white-space:pre-wrap;background:#f6f6f6;padding:.6em}}
details summary{{cursor:pointer;color:#0645ad}} p{{margin:.4em 0}}
</style></head><body>
<h2>Gold label audit &mdash; {len(df)} items, worst lexical overlap first</h2>
<p>Mark each item 1 (the article supports the answer) or 0 (it does not) in the
accompanying CSV's <code>verdict</code> column. Red border = lexical overlap &lt; 0.3
(allow paraphrase; judge semantics, not word overlap).</p>
{''.join(cards)}
</body></html>"""
    Path(a.out).with_suffix(".html").write_text(page, encoding="utf-8")
    print(df[["gold_lang", "containment"]].groupby("gold_lang").describe())
    print(f"wrote {csv_path} and {Path(a.out).with_suffix('.html')} ({len(df)} items)")


if __name__ == "__main__":
    main()
