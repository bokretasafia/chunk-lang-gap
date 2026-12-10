"""End-to-end plumbing test on a few real legal documents, no GPU, no model download."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sc.aggregate import main as agg_main  # noqa: E402
from sc.evalrun import evaluate_shard  # noqa: E402

WORK = ROOT / "data" / "smoke"


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    rel = pd.read_parquet(ROOT / "data" / "legal_corpus.parquet")
    rel["lang"] = rel["language"].map({"arabic": "ar", "english": "en"})

    docs, qa = [], []
    for lang in ("en", "ar"):
        for r in rel[rel["lang"] == lang].head(20).itertuples():
            doc_id = f"legal:{r.law_id}"
            docs.append(dict(doc_id=doc_id, corpus="legal", lang=lang, text=r.content))
            title = next((ln.strip("# ").strip() for ln in r.content.splitlines() if ln.strip()), "")
            question = title[:200] or " ".join(r.content.split()[:20])
            qa.append(dict(qa_id=f"legal:{r.law_id}", corpus="legal",
                           question_ar=question, question_en=question,
                           gold_doc_id=doc_id, gold_article=None, keep=True))

    pd.DataFrame(docs).to_parquet(WORK / "corpus.parquet", index=False)
    pd.DataFrame(qa).to_parquet(WORK / "qa.parquet", index=False)

    for lang in ("en", "ar"):
        evaluate_shard(
            corpus_parquet=str(WORK / "corpus.parquet"),
            qa_parquet=str(WORK / "qa.parquet"),
            out_dir=str(WORK / "results"),
            corpus="legal", doc_lang=lang, model="e5-large",
            units=("token", "char", "article"),
            token_sizes=(48, 96), char_sizes=(200,), overlaps=(0.0,),
            device="cpu", fake=True,
        )

    agg_main(["--results-dir", str(WORK / "results"), "--reps", "100"])
    summary = (WORK / "results" / "summary.md").read_text()
    print(summary[:1500])
    assert (WORK / "results" / "metrics_test_selected.csv").exists()
    print("\nsmoke OK")


if __name__ == "__main__":
    main()
