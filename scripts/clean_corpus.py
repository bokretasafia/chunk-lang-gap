"""Remove website boilerplate from the SCRAPED documents of corpus.parquet.

Why: every scraped document starts with site chrome (Home / Legislations / title /
gazette metadata / English disclaimer) and 95 of 112 scraped Arabic and 67 of 76 scraped
English documents then carry a table of contents (one short "Article (N) Title" line per
article). The released documents have none of this. These chunks contain no answers, they
are near-duplicates across laws, and under doc-level relevance a table-of-contents chunk
of the right law counts as a hit.

  python clean_corpus.py --in  ~/data/frozen/corpus.parquet \
                         --out ~/data/frozen/corpus_clean.parquet \
                         --report ~/data/frozen/clean_report.csv

Released documents are never touched. doc_ids, titles, sources stay identical, so the
gold labels and the question file remain valid. Docs where the rule would remove more
than 40% of the text are kept unchanged and flagged in the report.
"""
from __future__ import annotations

import argparse
import re

import pandas as pd

LAB_AR = re.compile(r"^\s*(?:#+\s*)?المادة\s*\(?\s*[\d\u0660-\u0669]+\s*\)?")
LAB_EN = re.compile(r"^\s*(?:#+\s*)?(?:Article|Section)\s*\(?\s*\d+\s*\)?", re.I)
META = re.compile(
    r"Legislation Amendments|Legislation State|Official Gazette No|Disclaimer\s*:|"
    r"تعديلات التشريع|حالة التشريع|عدد الجريدة الرسمية|الفهرس|Index\b|Table of Contents")


def _is_label(line: str, lab) -> bool:
    s = line.strip()
    return bool(s) and len(s) <= 130 and bool(lab.match(s)) and not re.search(r"[.:;،]\s*$", s)


CHAP = re.compile(r"^\s*(?:#+\s*)?(?:الباب|الفصل|الفرع|القسم|الجزء|Part|Chapter|Section|Title|Division|Branch)\b", re.I)


def _is_head(line: str) -> bool:
    """Markdown heading OR a short chapter/part title line (table-of-contents style)."""
    s = line.strip()
    return s.startswith("#") or (len(s) <= 160 and bool(CHAP.match(s)) and not s.endswith("."))


def _toc_step(text: str, lang: str) -> tuple[str, str]:
    lab = LAB_AR if lang == "ar" else LAB_EN
    lines = text.split("\n")
    n = len(lines)
    # 1) table of contents: first run (>=5 label lines) made only of label/heading/blank lines
    i = 0
    while i < n:
        if _is_label(lines[i], lab):
            j, cnt = i, 0
            while j < n and (not lines[j].strip() or _is_label(lines[j], lab) or _is_head(lines[j])):
                cnt += (1 if _is_label(lines[j], lab) else 0)
                j += 1
            if cnt >= 5:
                last = max(k for k in range(i, j) if _is_label(lines[k], lab))
                k = last
                while True:                      # keep chapter headings that directly precede it
                    p = k - 1
                    while p >= i and not lines[p].strip():
                        p -= 1
                    if p >= i and _is_head(lines[p]) and not _is_label(lines[p], lab):
                        k = p
                    else:
                        break
                return "\n".join(lines[k:]).lstrip("\n"), "toc"
            i = max(j, i + 1)
        else:
            i += 1
    return text, "none"


def clean_doc(text: str, lang: str) -> tuple[str, str]:
    lab = LAB_AR if lang == "ar" else LAB_EN
    lines = text.split("\n")
    n = len(lines)
    # 1) table of contents; repeat because a broken first run can leave a remnant
    cur, hit = text, False
    for _ in range(3):
        new, mode = _toc_step(cur, lang)
        if mode != "toc" or new == cur:
            break
        cur, hit = new, True
    if hit:
        return cur, "toc"
    # 2) no table of contents: cut only the site header / metadata block (first 80 lines)
    m = -1
    for k, ln in enumerate(lines[:80]):
        if META.search(ln):
            m = k
    if m >= 0:
        k = m + 1
        while k < n and not lines[k].strip():
            k += 1
        if k < n and _is_head(lines[k]) and len(lines[k].strip()) < 60:   # the metadata value
            k += 1
        while k < n and not lines[k].strip():
            k += 1
        if k < n and re.match(r"\s*Disclaimer", lines[k]):
            k += 1
        return "\n".join(lines[k:]).lstrip("\n"), "meta_only"
    return text, "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    a = ap.parse_args()
    df = pd.read_parquet(a.inp)
    rows, texts = [], []
    for r in df.itertuples():
        new, mode = r.text, "released_untouched"
        if getattr(r, "source", "") == "scraped":
            new, mode = clean_doc(r.text, r.lang)
            share = 1 - len(new) / max(1, len(r.text))
            if share > 0.40:
                new, mode = r.text, f"FLAG_kept_original(removed_{share:.0%})"
        texts.append(new)
        rows.append(dict(doc_id=r.doc_id, lang=r.lang, source=getattr(r, "source", ""), mode=mode,
                         chars_before=len(r.text), chars_after=len(new),
                         removed_share=round(1 - len(new) / max(1, len(r.text)), 4),
                         new_start=new[:160].replace("\n", " ")))
    out = df.copy()
    out["text"] = texts
    out.to_parquet(a.out, index=False)
    rep = pd.DataFrame(rows)
    rep.to_csv(a.report, index=False)
    print(rep.groupby(["lang", "source", "mode"]).agg(
        docs=("doc_id", "size"), median_removed=("removed_share", "median"),
        max_removed=("removed_share", "max")).round(3).to_string())
    print(f"\nwrote {a.out}\nwrote {a.report}  (open it and read ~15 'new_start' cells)")


if __name__ == "__main__":
    main()
