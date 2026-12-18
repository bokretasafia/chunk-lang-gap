"""Count near-empty chunks for every chunking configuration (needs only the tokenizer, no GPU).

  export PYTHONPATH=~/chunk-lang-gap/src
  python tiny_chunk_audit.py --corpus-parquet ~/data/frozen/corpus_clean.parquet \
         --out ~/results_fixed/tiny_chunk_audit.csv

After apply_fixes2.py every row should show punct_only = 0 and lt16 = 0.
(Run it BEFORE the fix too, if you want the 'before' numbers for the paper:
 apply_fixes2.py keeps the old file as src/sc/chunking.py.bak2.)
"""
import argparse
import re

import pandas as pd

from sc.chunking import make_chunks

CONFIGS = ([("token", s) for s in (64, 128, 256, 448)] + [("char", s) for s in (240, 480, 960, 1600)]
           + [("article", 448), ("article_m", 448)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="intfloat/multilingual-e5-large")
    ap.add_argument("--fake-tokenizer", action="store_true")
    a = ap.parse_args()
    if a.fake_tokenizer:
        from sc.encoders import get_encoder
        tok = get_encoder("e5-large", device="cpu", fake=True).tokenizer
    else:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model)
    c = pd.read_parquet(a.corpus_parquet)
    rows = []
    for lang in ("ar", "en"):
        docs = c[c.lang == lang].to_dict("records")
        for unit, size in CONFIGS:
            ch = [x for d in docs for x in make_chunks(d, unit, size, 0.0, tok)]
            n = pd.Series([x.n_tokens for x in ch])
            rows.append(dict(lang=lang, unit=unit, size=size, chunks=len(ch),
                             punct_only=sum(1 for x in ch if not re.search(r"\w", x.text)),
                             lt4=int((n < 4).sum()), lt16=int((n < 16).sum()), lt32=int((n < 32).sum()),
                             min_tok=int(n.min()), median_tok=int(n.median()), max_tok=int(n.max())))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
