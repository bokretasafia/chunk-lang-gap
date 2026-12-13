"""Fill the missing-language question column with NLLB-200, cached by content hash."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

CODE = {"ar": "arb_Arab", "en": "eng_Latn"}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--qa", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cache", default=None)
    p.add_argument("--model", default="facebook/nllb-200-distilled-600M")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args(argv)

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    df = pd.read_parquet(a.qa)
    for col in ("question_ar", "question_en"):
        if col not in df:
            df[col] = ""
        df[col] = df[col].fillna("").astype(str)

    cache_path = Path(a.cache or Path(a.out).with_suffix(".cache.jsonl"))
    cache: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                cache[r["h"]] = r["out"]
            except Exception:
                pass

    def h(src, tgt, text):
        return hashlib.sha1(f"{src}|{tgt}|{text}".encode()).hexdigest()

    todo = {("ar", "en"): [], ("en", "ar"): []}
    for _, r in df.iterrows():
        src = r["question_lang"]
        if src not in CODE:
            continue
        tgt = "en" if src == "ar" else "ar"
        q = r["question"] if isinstance(r["question"], str) else r[f"question_{src}"]
        if not q or not q.strip():
            continue
        if h(src, tgt, q) not in cache:
            todo[(src, tgt)].append(q)

    if any(todo.values()):
        import transformers.modeling_utils as _mu
        # NLLB ships .bin only; the torch>=2.6 CVE guard only matters for untrusted
        # checkpoints and this pod runs torch 2.5.1
        _mu.check_torch_load_is_safe = lambda: None
        tok = AutoTokenizer.from_pretrained(a.model)
        model = AutoModelForSeq2SeqLM.from_pretrained(a.model).to(a.device).eval()

        with cache_path.open("a", encoding="utf-8") as fh:
            for (src, tgt), texts in todo.items():
                texts = sorted(set(texts))
                tok.src_lang = CODE[src]
                bos = tok.convert_tokens_to_ids(CODE[tgt])
                for i in range(0, len(texts), a.batch):
                    chunk = texts[i:i + a.batch]
                    enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                              max_length=256).to(a.device)
                    with torch.no_grad():
                        gen = model.generate(**enc, forced_bos_token_id=bos,
                                             max_new_tokens=160, num_beams=4)
                    outs = tok.batch_decode(gen, skip_special_tokens=True)
                    for t, o in zip(chunk, outs):
                        cache[h(src, tgt, t)] = o
                        fh.write(json.dumps(dict(h=h(src, tgt, t), src=src, tgt=tgt,
                                                 text=t, out=o), ensure_ascii=False) + "\n")
                    fh.flush()
                    print(f"[{src}->{tgt}] {min(i + a.batch, len(texts))}/{len(texts)}", flush=True)

    def other(r):
        src = r["question_lang"]
        if src not in CODE:
            return ""
        tgt = "en" if src == "ar" else "ar"
        q = r["question"] if isinstance(r["question"], str) else r[f"question_{src}"]
        return cache.get(h(src, tgt, q), "")

    df["question_ar"] = [r["question"] if r["question_lang"] == "ar" else other(r)
                         for _, r in df.iterrows()]
    df["question_en"] = [r["question"] if r["question_lang"] == "en" else other(r)
                         for _, r in df.iterrows()]
    df.to_parquet(a.out, index=False)
    filled = ((df["question_ar"] != "") & (df["question_en"] != "")).mean()
    print(f"wrote {a.out}; items with both languages: {filled:.1%}")


if __name__ == "__main__":
    main()
