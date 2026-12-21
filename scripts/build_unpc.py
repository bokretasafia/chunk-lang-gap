#!/usr/bin/env python
"""Build the UNPC Arabic-English parallel corpus (300 document pairs) and verified questions.

Source: United Nations Parallel Corpus v1.0 (Ziemski, Junczys-Dowmunt, Pouliquen, LREC 2016),
plain-text ar-en bitext (UNv1.0.ar-en.tar.gz.00/.01) from
https://www.un.org/dgacm/en/content/uncorpus/Download .

Rule: an LLM may write QUESTIONS only. Documents come from the UN corpus.

Stages (all deterministic and resumable; intermediates and the LLM cache live in data/unpc/):
  python scripts/build_unpc.py --stage corpus     # filters -> corpus.parquet, sentences.parquet
  python scripts/build_unpc.py --stage estimate   # anchor candidates + LLM call/token/hour estimate (no LLM calls)
  python scripts/build_unpc.py --stage questions  # generate / adapt / verify (v2) with a cached LLM backend
  python scripts/build_unpc.py --stage report     # audit_sheet_unpc_v2.csv, README_unpc.md, build_report.md

prompt_version v2: generator Qwen/Qwen2.5-14B-Instruct, verifier mistralai/Mistral-Nemo-Instruct-2407 (4-bit NF4
on the MIG slice; no 7B fallback); the previous v1 qa.parquet is kept as qa_v1.parquet.
Selection thresholds and question rules are documented in data/unpc/README_unpc.md.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
UNPC = Path(os.environ.get("UNPC_DIR", str(ROOT / "data" / "unpc")))
RAW = UNPC / "raw"
AR_EN_DIR = RAW / "ar-en"
WORK = UNPC / "work"
CACHE_DIR = UNPC / "llm_cache"

IDS_FILE = AR_EN_DIR / "UNv1.0.ar-en.ids"
EN_FILE = AR_EN_DIR / "UNv1.0.ar-en.en"
AR_FILE = AR_EN_DIR / "UNv1.0.ar-en.ar"
LID_MODEL = Path(os.environ.get("UNPC_LID_MODEL", str(RAW / "lid.176.bin")))

URL_BASE = "https://www.un.org/dgacm/sites/www.un.org.dgacm/files/files/UNCORPUS"
ARCHIVE_PARTS = ("UNv1.0.ar-en.tar.gz.00", "UNv1.0.ar-en.tar.gz.01")
LID_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"

# ---------------- fixed configuration (also written into README_unpc.md) ----------------
SEED = 20260418
TOKENIZER_NAME = "intfloat/multilingual-e5-large"
LID_MODEL_NAME = "lid.176.bin"
PROMPT_VERSION = "v2"
REQUIRED_GEN_MODEL = "Qwen/Qwen2.5-14B-Instruct"
REQUIRED_VERIFY_MODEL = "mistralai/Mistral-Nemo-Instruct-2407"
FORBIDDEN_7B_MODELS = ("qwen/qwen2.5-7b-instruct", "mistralai/mistral-7b-instruct-v0.3")

MIN_SENTENCES = 80
MIN_TOKENS = 3000
MAX_TOKENS = 40000
TOKEN_RATIO_LO, TOKEN_RATIO_HI = 0.6, 1.6
CHAR_RATIO_LO, CHAR_RATIO_HI = 0.3, 3.0
CHAR_RATIO_MIN_SHARE = 0.95
MAX_IDENTICAL_SHARE = 0.05

SHINGLE_N = 5
MINHASH_K = 128
DUP_JACCARD = 0.30
DUP_PREFILTER = 0.15

TARGET_DOCS = 300
YEAR_BINS = (("1990-99", 1990, 1999), ("2000-09", 2000, 2009), ("2010-14", 2010, 2014))
FAMILIES = ("A", "S", "E", "other")

ANCHORS_PER_QUARTILE = 2
ANCHOR_TOK_LO, ANCHOR_TOK_HI = 12, 60
CONTEXT_WINDOW = 3
TARGET_QUESTIONS = 800
MIN_DOCS_WITH_QUESTIONS = 250
MAX_Q_PER_DOC = 6
PROVENANCE_TOL = 0.05
ANCHOR_ROUNDS = 4
LID_MIN = 0.8
WORD_COUNT_LO, WORD_COUNT_HI = 3, 25
WORD_RATIO_LO, WORD_RATIO_HI = 0.5, 2.0
OVERLAP_MAX = 0.30
ANSWER_F1_MIN = 0.4
YESNO_MAX_TOKENS = 24

# LLM pricing / speed assumptions used only for the printed estimate
EST_OUT_TOKENS = dict(fact=120, generate=170, adapt=90, verify=40, same_answer=8, presupp=8,
                      specific=8, fluency=8, backtrans=80, faithful=8)
EST_SPEED_OUT_TOK_S = 550.0     # batched 14B-class model on a 47GB MIG slice
EST_SPEED_PREFILL_TOK_S = 3000.0
EST_FACT_BEARING_SHARE = 0.38   # v1 measured: ~590 generated candidates per round / 1574 round-0 local-pass anchors
EST_V1_MEASURED = dict(gen_model="Qwen/Qwen2.5-7B-Instruct", verify_model="mistralai/Mistral-7B-Instruct-v0.3",
                       calls=7300, seconds=9872.9, seconds_per_call=1.352, batch_size=4, load_in_4bit=True)


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def rng_for(*parts) -> random.Random:
    key = "|".join(str(p) for p in parts)
    return random.Random(int(sha1_hex(key)[:16], 16))


def ensure_dirs():
    for d in (RAW, WORK, CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ======================================================================================
# Tokenisation helpers (intfloat/multilingual-e5-large tokenizer)
# ======================================================================================
_TOK = None


def _tok_worker_init():
    global _TOK
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    _TOK.model_max_length = 10 ** 9


def _tok_count_one(text: str) -> int:
    return len(_TOK(text, add_special_tokens=False)["input_ids"])


def _tok_worker_count_pair(pair):
    en, ar = pair
    return _tok_count_one(en), _tok_count_one(ar)


def _tok_worker_count_batch(texts):
    return [_tok_count_one(t) for t in texts]


def _pool():
    n = max(1, min(16, (os.cpu_count() or 2) - 2))
    return ProcessPoolExecutor(max_workers=n, initializer=_tok_worker_init)


def count_tokens_pairs(pairs: list[tuple[str, str]]) -> list[tuple[int, int]]:
    if not pairs:
        return []
    with _pool() as ex:
        return list(ex.map(_tok_worker_count_pair, pairs, chunksize=max(1, len(pairs) // 64)))


def count_tokens_texts(texts: list[str]) -> list[int]:
    if not texts:
        return []
    step = max(50, len(texts) // 64)
    chunks = [texts[i:i + step] for i in range(0, len(texts), step)]
    with _pool() as ex:
        res = list(ex.map(_tok_worker_count_batch, chunks))
    return [n for part in res for n in part]


# ======================================================================================
# Stage: raw download (already extracted files are reused)
# ======================================================================================
def download_raw():
    """Fetch the two ar-en archive parts and the fastText lid.176 model if missing."""
    import urllib.request
    ensure_dirs()
    ua = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
          "(KHTML, like Gecko) Chrome/126.0 Safari/537.36")
    if not EN_FILE.exists() or not AR_FILE.exists() or not IDS_FILE.exists():
        for part in ARCHIVE_PARTS:
            dst = RAW / part
            if dst.exists() and dst.stat().st_size > 0:
                continue
            print(f"downloading {part} ...", flush=True)
            req = urllib.request.Request(f"{URL_BASE}/{part}", headers={"User-Agent": ua})
            with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
                while True:
                    b = r.read(8 << 20)
                    if not b:
                        break
                    f.write(b)
        import tarfile
        cat = RAW / "ar-en.tar.gz"
        with open(cat, "wb") as f:
            for part in ARCHIVE_PARTS:
                f.write((RAW / part).read_bytes())
        with tarfile.open(cat, "r:gz") as tf:
            tf.extractall(RAW)
        cat.unlink()
    if not LID_MODEL.exists():
        print("downloading lid.176.bin ...", flush=True)
        req = urllib.request.Request(LID_URL, headers={"User-Agent": ua})
        with urllib.request.urlopen(req, timeout=120) as r, open(LID_MODEL, "wb") as f:
            while True:
                b = r.read(8 << 20)
                if not b:
                    break
                f.write(b)
    print("raw files present")


# ======================================================================================
# Stage: corpus
# ======================================================================================
def _parse_ids_token(tok: str):
    parts = tok.split(":")
    if len(parts) != 3:
        return None
    return parts[0], int(parts[1]), int(parts[2])


def scan_ids() -> pd.DataFrame:
    """Per-document alignment statistics from the ids file (cached)."""
    cache = WORK / "doc_stats_raw.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    docs = {}
    with open(IDS_FILE, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f):
            toks = line.rstrip("\n").split(" ")
            if len(toks) < 3:
                continue
            p = toks[0]
            d = docs.get(p)
            if d is None:
                d = docs[p] = dict(path=p, first=ln, last_line=ln, n=0, n11=0, nnm=0,
                                   order_bad=0, _last=None)
            d["last_line"] = ln
            d["n"] += 1
            rest = toks[1:]
            if len(rest) == 2 and rest[0].startswith("ar:") and rest[1].startswith("en:"):
                a = _parse_ids_token(rest[0])
                b = _parse_ids_token(rest[1])
                if a is not None and b is not None:
                    ka = (a[1], a[2])
                    kb = (b[1], b[2])
                    d["n11"] += 1
                    if d["_last"] is not None and (ka <= d["_last"][0] or kb <= d["_last"][1]):
                        d["order_bad"] += 1
                    d["_last"] = (ka, kb)
                    continue
            d["nnm"] += 1
    df = pd.DataFrame([{k: v for k, v in d.items() if k != "_last"} for d in docs.values()])
    df.to_parquet(cache, index=False)
    return df


def extract_lines(ok: pd.DataFrame) -> pd.DataFrame:
    """Sentence pairs for docs with n>=80 that are fully 1-to-1 and monotonically ordered (cached)."""
    cache = WORK / "ok_docs_lines.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    wanted = {}
    for r in ok.itertuples():
        for i in range(int(r.first), int(r.last_line) + 1):
            wanted[i] = r.path
    rows = []
    with open(EN_FILE, "r", encoding="utf-8", newline="") as fe, \
            open(AR_FILE, "r", encoding="utf-8", newline="") as fa:
        for i, (le, la) in enumerate(zip(fe, fa)):
            if i in wanted:
                rows.append((wanted[i], i, le.rstrip("\r\n"), la.rstrip("\r\n")))
    df = pd.DataFrame(rows, columns=["path", "line_no", "en", "ar"])
    df.to_parquet(cache, index=False)
    return df


def empty_clean_caches():
    for name in ("doc_token_preclean.parquet", "clean_docs.parquet", "doc_token_postclean.parquet",
                 "doc_stats_clean.parquet"):
        p = WORK / name
        if p.exists():
            p.unlink()


# ---- boilerplate rules (deterministic, applied to both languages; a pair is dropped if either side triggers)
SYM_RE = re.compile(
    r"^[*•]?\s*\(?\[?[A-Z][A-Z0-9]{0,5}(?:[/.][A-Z0-9][A-Za-z0-9._-]*)+\)?\]?\.?$")
GE_RE = re.compile(r"^GE\.\d{2}-\d{5,6}\b")
VF_RE = re.compile(r"^V\.\d{2}-\d{5,6}\w*$")
HDR_EN_RE = re.compile(
    r"^(?:distr\.?|general|restricted|limited|original\s*:.*|page\s*\d+|\d+\s*page)$", re.I)
HDR_AR_RE = re.compile(r"^(?:توزيع|عام|مقيد|محدود|الصفحة\s*[0-9٠-٩]+)$")
CONT_RE = re.compile(r"^(?:(?:table of )?contents\.?|المحتويات|جدول المحتويات)$", re.I)
DATE_EN_RE = re.compile(r"^\d{1,2}\s+[A-Za-z]+\s+\d{4}$")
DATE_AR_RE = re.compile(r"^[0-9٠-٩]{1,2}\s+\S+(?:\s+\S+)?\s+[0-9٠-٩]{4}$")
SENT_END_RE = re.compile(r"[.!?؟:][\"'\)\]]*$")

HEADER_SCAN = 25
HEADER_SCAN_LAST = 20
TOC_MAX_LINES = 15

CLEAN_RULES = ("b1_symbol", "b2_header", "b3_toc", "b4_repeated", "b5_short_numeric", "b6_date_header")


def n_letters(s: str) -> int:
    return sum(ch.isalpha() for ch in s)


def nonletter_share(s: str) -> float:
    chars = [ch for ch in s if not ch.isspace()]
    if not chars:
        return 1.0
    return sum(1 for ch in chars if not ch.isalpha()) / len(chars)


def clean_doc_pairs(en: list[str], ar: list[str]):
    """Return (keep_mask, rule_counts). Rules b1..b6 as documented in README_unpc.md."""
    n = len(en)
    flags = [set() for _ in range(n)]
    en_s = [str(s).strip() for s in en]
    ar_s = [str(s).strip() for s in ar]

    for i in range(n):
        e, a = en_s[i], ar_s[i]
        # b1: bare document symbols / UN codes
        if SYM_RE.match(e) or GE_RE.match(e) or VF_RE.match(e) or SYM_RE.match(a):
            flags[i].add("b1_symbol")
        # b2: page header/footer words
        if HDR_EN_RE.match(e) or HDR_AR_RE.match(a):
            flags[i].add("b2_header")
        # b5: fewer than 4 letters or more than 50% digits/punctuation (either language)
        if n_letters(e) < 4 or n_letters(a) < 4 or nonletter_share(e) > 0.5 or nonletter_share(a) > 0.5:
            flags[i].add("b5_short_numeric")

    # b4: a line repeated more than 3 times in the document (per language, then union)
    for arr, key in ((en_s, "en"), (ar_s, "ar")):
        norm = [re.sub(r"\s+", " ", s).strip().casefold() for s in arr]
        cnt = Counter(norm)
        bad = {k for k, v in cnt.items() if v > 3}
        if bad:
            for i in range(n):
                if norm[i] in bad:
                    flags[i].add("b4_repeated")

    # b6: date-only line inside a document's leading header block
    hdr_doc = any(("b1_symbol" in flags[i] or "b2_header" in flags[i])
                  for i in range(min(n, HEADER_SCAN)))
    if hdr_doc:
        for i in range(min(n, HEADER_SCAN_LAST + 1)):
            if DATE_EN_RE.match(en_s[i]) or DATE_AR_RE.match(ar_s[i]):
                flags[i].add("b6_date_header")

    # b3: table of contents: a Contents heading followed by short lines without sentence-final punctuation
    for i in range(n):
        if CONT_RE.match(en_s[i]) or CONT_RE.match(ar_s[i]):
            flags[i].add("b3_toc")
            j = i + 1
            while j < n and j <= i + TOC_MAX_LINES:
                t = en_s[j]
                if SENT_END_RE.search(t) or len(t.split()) > 30:
                    break
                flags[j].add("b3_toc")
                j += 1
            break

    keep = np.array([len(f) == 0 for f in flags], dtype=bool)
    counts = Counter()
    for f in flags:
        for r in f:
            counts[r] += 1
    return keep, counts


def year_bin(y: int) -> str:
    for name, lo, hi in YEAR_BINS:
        if lo <= y <= hi:
            return name
    return "other"


def family_of(path: str) -> str:
    parts = path.split("/")
    f = parts[1].upper() if len(parts) > 1 else "?"
    return f if f in ("A", "S", "E") else "other"


def doc_type_of(path: str) -> str:
    parts = [p.lower() for p in path.split("/")]
    segs = parts[1:]
    if any(p == "res" for p in segs):
        return "resolution"
    if any(p.startswith("pv") for p in segs):
        return "verbatim_record"
    if any(p.startswith("sr") for p in segs):
        return "summary_record"
    if any(p == "wp" for p in segs):
        return "working_paper"
    if any(p == "dp" for p in segs):
        return "draft_proposal"
    if any(p == "inf" for p in segs):
        return "information_note"
    return "document"


def symbol_of(path: str) -> str:
    # the ids path is <year>/<symbol path with '_' standing for '/' or '.'>; drop the leading year
    parts = path.split("/")
    return "/".join(parts[1:]).upper() if len(parts) > 1 else path.upper()


def make_doc_id(path: str) -> str:
    return "unpc:" + path.replace("/", "-")


# ---- near-duplicate control: 5-sentence-shingle bottom-k MinHash over English sentences
def norm_for_shingle(s: str) -> str:
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    s = re.sub(r"\W+", " ", s).strip()
    return s


def shingle_set(en_sents: list[str]) -> set[str]:
    norm = [norm_for_shingle(s) for s in en_sents]
    if len(norm) < SHINGLE_N:
        return set()
    return {"\x1f".join(norm[i:i + SHINGLE_N]) for i in range(len(norm) - SHINGLE_N + 1)}


def bottom_k(shingles: set[str], k: int = MINHASH_K) -> list[int]:
    hs = sorted(int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "big")
                for s in shingles)
    return hs[:k]


def dedup_docs(docs: dict, log: list) -> list[str]:
    """docs: path -> {'en': [...], ...}; returns kept paths (longer doc wins, tie -> doc_id)."""
    paths = sorted(docs, key=lambda p: (-len(docs[p]["en"]), p))
    sets = {p: shingle_set(docs[p]["en"]) for p in paths}
    sigs = {p: set(bottom_k(sets[p])) for p in paths}
    kept: list[str] = []
    dropped: list[dict] = []
    for p in paths:
        dup_of = None
        for q in kept:
            if not sigs[p] or not sigs[q]:
                continue
            est = len(sigs[p] & sigs[q]) / MINHASH_K
            if est < DUP_PREFILTER:
                continue
            union = len(sets[p] | sets[q])
            jac = len(sets[p] & sets[q]) / union if union else 0.0
            if jac >= DUP_JACCARD:
                dup_of = (q, jac, est)
                break
        if dup_of is None:
            kept.append(p)
        else:
            dropped.append(dict(path=p, dup_of=dup_of[0], jaccard=round(dup_of[1], 4),
                                minhash_est=round(dup_of[2], 4)))
    log.append(dict(rule="e_near_duplicates", docs_in=len(paths), docs_out=len(kept),
                    dropped=len(dropped), pairs=dropped[:200]))
    return kept


def stratified_sample(paths: list[str], target: int, log: list) -> list[str]:
    cells = defaultdict(list)
    for p in paths:
        cells[(year_bin(int(p[:4])), family_of(p))].append(p)
    for k in cells:
        cells[k].sort()
    keys = sorted(cells)
    sizes = {k: len(cells[k]) for k in keys}
    alloc = {k: 0 for k in keys}
    active = list(keys)
    remaining = min(target, sum(sizes.values()))
    while remaining > 0 and active:
        tot = sum(sizes[k] - alloc[k] for k in active)
        if tot <= 0:
            break
        raw = {k: remaining * (sizes[k] - alloc[k]) / tot for k in active}
        floor = {k: int(math.floor(raw[k])) for k in active}
        for k in active:
            alloc[k] += min(floor[k], sizes[k] - alloc[k])
        remaining = target - sum(alloc.values())
        if remaining <= 0:
            break
        # largest remainder
        rem = sorted(active, key=lambda k: (-(raw[k] - floor[k]), k))
        gave = False
        for k in rem:
            if remaining <= 0:
                break
            if alloc[k] < sizes[k]:
                alloc[k] += 1
                remaining -= 1
                gave = True
        active = [k for k in active if alloc[k] < sizes[k]]
        if not gave:
            break
    chosen = []
    cell_info = {}
    for idx, k in enumerate(keys):
        if alloc[k] <= 0:
            continue
        rng = rng_for(SEED, "sample", k[0], k[1])
        picked = rng.sample(cells[k], alloc[k])
        chosen.extend(picked)
        cell_info[f"{k[0]}|{k[1]}"] = dict(available=len(cells[k]), sampled=alloc[k])
    chosen = sorted(chosen)
    log.append(dict(rule="f_stratified_sample", docs_available=len(paths), docs_sampled=len(chosen),
                    cells=cell_info))
    return chosen


def build_corpus():
    """Run selection steps (a)-(f), write corpus.parquet and sentences.parquet."""
    ensure_dirs()
    t0 = time.time()
    log: list[dict] = []

    # ---------- (a) alignment ----------
    stats = scan_ids()
    total_docs = len(stats)
    total_lines = int(stats["n"].sum())
    log.append(dict(rule="raw_ids_documents", docs_in=total_docs, docs_out=total_docs, lines=total_lines))
    a1 = stats[stats["n11"] == stats["n"]]
    log.append(dict(rule="a_all_lines_1to1", docs_in=total_docs, docs_out=len(a1),
                    lines=int(a1["n"].sum()), note="both language versions present on every line; all lines 1-to-1"))
    a2 = a1[a1["order_bad"] == 0]
    log.append(dict(rule="a_sentence_order_ok", docs_in=len(a1), docs_out=len(a2), lines=int(a2["n"].sum())))
    a3 = a2[a2["n"] >= MIN_SENTENCES]
    log.append(dict(rule="b_min_sentences", docs_in=len(a2), docs_out=len(a3), lines=int(a3["n"].sum()),
                    threshold=MIN_SENTENCES))

    lines = extract_lines(a3)
    docs0 = {}
    for p, g in lines.groupby("path", sort=True):
        docs0[p] = dict(en=g["en"].tolist(), ar=g["ar"].tolist())

    # ---------- (b) token thresholds ----------
    tok_cache = WORK / "doc_token_preclean.parquet"
    if tok_cache.exists():
        tokdf = pd.read_parquet(tok_cache)
    else:
        paths = sorted(docs0)
        pairs = [("\n\n".join(docs0[p]["en"]), "\n\n".join(docs0[p]["ar"])) for p in paths]
        counts = count_tokens_pairs(pairs)
        tokdf = pd.DataFrame(dict(path=paths, tok_en=[c[0] for c in counts], tok_ar=[c[1] for c in counts]))
        tokdf.to_parquet(tok_cache, index=False)
    tokdf = tokdf.set_index("path")
    fail_lt = fail_gt = 0
    b_paths = []
    for p in sorted(docs0):
        te, ta = int(tokdf.loc[p, "tok_en"]), int(tokdf.loc[p, "tok_ar"])
        if te < MIN_TOKENS or ta < MIN_TOKENS:
            fail_lt += 1
        elif te > MAX_TOKENS or ta > MAX_TOKENS:
            fail_gt += 1
        else:
            b_paths.append(p)
    log.append(dict(rule="b_tokens_3000_40000_both", docs_in=len(docs0), docs_out=len(b_paths),
                    dropped_below=MIN_TOKENS, dropped_above=MAX_TOKENS, n_below=fail_lt, n_above=fail_gt,
                    lines=int(sum(len(docs0[p]["en"]) for p in b_paths))))

    # ---------- (c) language-length sanity ----------
    c1 = []
    for p in b_paths:
        te, ta = int(tokdf.loc[p, "tok_en"]), int(tokdf.loc[p, "tok_ar"])
        r = ta / max(te, 1)
        if TOKEN_RATIO_LO <= r <= TOKEN_RATIO_HI:
            c1.append(p)
    log.append(dict(rule="c_token_ratio_range", docs_in=len(b_paths), docs_out=len(c1),
                    range=[TOKEN_RATIO_LO, TOKEN_RATIO_HI]))

    def pair_char_ratio_ok(p):
        en, ar = docs0[p]["en"], docs0[p]["ar"]
        ok = sum(1 for e, a in zip(en, ar)
                 if CHAR_RATIO_LO <= len(a) / max(len(e), 1) <= CHAR_RATIO_HI)
        return ok / len(en) >= CHAR_RATIO_MIN_SHARE

    def identical_share(p):
        en, ar = docs0[p]["en"], docs0[p]["ar"]
        eq = sum(1 for e, a in zip(en, ar) if e.strip() == a.strip())
        return eq / len(en)

    c2 = [p for p in c1 if pair_char_ratio_ok(p)]
    log.append(dict(rule="c_char_ratio_pairs", docs_in=len(c1), docs_out=len(c2),
                    min_share=CHAR_RATIO_MIN_SHARE, range=[CHAR_RATIO_LO, CHAR_RATIO_HI]))
    c3 = [p for p in c2 if identical_share(p) <= MAX_IDENTICAL_SHARE]
    log.append(dict(rule="c_untranslated_pairs", docs_in=len(c2), docs_out=len(c3),
                    max_share=MAX_IDENTICAL_SHARE))

    # ---------- (d) boilerplate removal ----------
    rule_totals = Counter()
    removed_pairs_total = 0
    rows = []
    for p in c3:
        en, ar = docs0[p]["en"], docs0[p]["ar"]
        keep, counts = clean_doc_pairs(en, ar)
        rule_totals.update(counts)
        removed_pairs_total += int((~keep).sum())
        for i in np.flatnonzero(keep):
            rows.append((p, int(i), en[i], ar[i]))
    clean_df = pd.DataFrame(rows, columns=["path", "orig_pos", "en", "ar"])
    write_parquet(clean_df, WORK / "clean_docs.parquet")
    clean_docs = {}
    for p, g in clean_df.groupby("path", sort=True):
        clean_docs[p] = dict(en=g["en"].tolist(), ar=g["ar"].tolist())

    # re-check thresholds after cleaning
    post_cache = WORK / "doc_token_postclean.parquet"
    if post_cache.exists():
        postdf = pd.read_parquet(post_cache)
    else:
        paths = sorted(clean_docs)
        pairs = [("\n\n".join(clean_docs[p]["en"]), "\n\n".join(clean_docs[p]["ar"])) for p in paths]
        counts = count_tokens_pairs(pairs)
        postdf = pd.DataFrame(dict(path=paths, tok_en=[c[0] for c in counts], tok_ar=[c[1] for c in counts]))
        postdf.to_parquet(post_cache, index=False)
    postdf = postdf.set_index("path")
    d_paths = []
    drop_n = drop_low = 0
    for p in sorted(clean_docs):
        n = len(clean_docs[p]["en"])
        te, ta = int(postdf.loc[p, "tok_en"]), int(postdf.loc[p, "tok_ar"])
        if n < MIN_SENTENCES:
            drop_n += 1
        elif te < MIN_TOKENS or ta < MIN_TOKENS or te > MAX_TOKENS or ta > MAX_TOKENS:
            drop_low += 1
        else:
            d_paths.append(p)
    log.append(dict(rule="d_boilerplate_removed", docs_in=len(c3), docs_out=len(d_paths),
                    pairs_in=sum(len(docs0[p]["en"]) for p in c3),
                    pairs_removed=removed_pairs_total, rule_hits=dict(rule_totals),
                    dropped_after_cleaning_short=drop_n, dropped_after_cleaning_tokens=drop_low))

    kept_docs = {p: clean_docs[p] for p in d_paths}

    # ---------- (e) near-duplicate control ----------
    e_paths = dedup_docs(kept_docs, log)

    # ---------- (f) stratified sample ----------
    f_paths = stratified_sample(e_paths, TARGET_DOCS, log)

    # ---------- write corpus.parquet / sentences.parquet ----------
    doc_meta = []
    sym_counter = Counter(symbol_of(p) for p in f_paths)
    sentence_rows = []
    corpus_rows = []
    for seq, p in enumerate(f_paths, start=1):
        doc_id = make_doc_id(p)
        sym = symbol_of(p)
        if sym_counter[sym] > 1:
            sym = p.upper().replace("/", "-")
        year = int(p[:4])
        fam = family_of(p)
        dtype = doc_type_of(p)
        en = kept_docs[p]["en"]
        ar = kept_docs[p]["ar"]
        n = len(en)
        tok_en = int(postdf.loc[p, "tok_en"])
        tok_ar = int(postdf.loc[p, "tok_ar"])
        text_en = "\n\n".join(en)
        text_ar = "\n\n".join(ar)
        doc_meta.append(dict(doc_seq=seq, doc_id=doc_id, path=p, symbol=sym, year=year,
                             year_bin=year_bin(year), family=fam, doc_type=dtype, title=sym,
                             n_sentences=n, n_tokens_e5_ar=tok_ar, n_tokens_e5_en=tok_en))
        for lang, sents, ntok in (("ar", ar, tok_ar), ("en", en, tok_en)):
            for i, s in enumerate(sents):
                line_id = f"{doc_id}:L{i:05d}"
                sentence_rows.append((doc_id, lang, i, line_id, s))
            corpus_rows.append(dict(doc_id=doc_id, corpus="unpc", lang=lang, title=sym,
                                    text="\n\n".join(sents), n_articles=0, source="un_official",
                                    n_sentences=n, n_tokens_e5=ntok, year=year, symbol=sym,
                                    doc_type=dtype))
    corpus = pd.DataFrame(corpus_rows, columns=(
        ["doc_id", "corpus", "lang", "title", "text", "n_articles", "source",
         "n_sentences", "n_tokens_e5", "year", "symbol", "doc_type"]))
    corpus["n_articles"] = corpus["n_articles"].astype("int64")
    corpus["n_sentences"] = corpus["n_sentences"].astype("int64")
    corpus["n_tokens_e5"] = corpus["n_tokens_e5"].astype("int64")
    corpus["year"] = corpus["year"].astype("int64")
    sentences = pd.DataFrame(sentence_rows, columns=["doc_id", "lang", "sent_idx", "line_id", "text"])
    sentences["sent_idx"] = sentences["sent_idx"].astype("int64")
    write_parquet(corpus, UNPC / "corpus.parquet")
    write_parquet(sentences, UNPC / "sentences.parquet")

    sel = dict(steps=log, docs=doc_meta, config=config_dict())
    (UNPC / "selection.json").write_text(json.dumps(sel, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {UNPC / 'corpus.parquet'} ({len(corpus)} rows), {UNPC / 'sentences.parquet'} "
          f"({len(sentences)} rows) in {time.time() - t0:.0f}s")
    print(pd.DataFrame([{k: v for k, v in s.items() if k not in ('pairs', 'cells', 'rule_hits')}
                        for s in log]).to_string(index=False))


def write_parquet(df: pd.DataFrame, path: Path):
    """Write parquet without pandas schema metadata (their readers run pandas 2.x on the cluster)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table.replace_schema_metadata(None), path)


def config_dict() -> dict:
    return dict(
        seed=SEED, tokenizer=TOKENIZER_NAME, min_sentences=MIN_SENTENCES,
        min_tokens=MIN_TOKENS, max_tokens=MAX_TOKENS,
        token_ratio=[TOKEN_RATIO_LO, TOKEN_RATIO_HI],
        char_ratio=[CHAR_RATIO_LO, CHAR_RATIO_HI], char_ratio_min_share=CHAR_RATIO_MIN_SHARE,
        max_identical_share=MAX_IDENTICAL_SHARE,
        boilerplate_rules=list(CLEAN_RULES),
        shingle_n=SHINGLE_N, minhash_k=MINHASH_K, dup_jaccard=DUP_JACCARD,
        target_docs=TARGET_DOCS, year_bins=[b[0] for b in YEAR_BINS], families=list(FAMILIES),
        anchors_per_quartile=ANCHORS_PER_QUARTILE, anchor_tokens=[ANCHOR_TOK_LO, ANCHOR_TOK_HI],
        context_window=CONTEXT_WINDOW, target_questions=TARGET_QUESTIONS,
        min_docs_with_questions=MIN_DOCS_WITH_QUESTIONS, max_q_per_doc=MAX_Q_PER_DOC,
        provenance_tol=PROVENANCE_TOL, anchor_rounds=ANCHOR_ROUNDS,
        lid_model=LID_MODEL_NAME, lid_min=LID_MIN,
        word_count=[WORD_COUNT_LO, WORD_COUNT_HI], overlap_max=OVERLAP_MAX,
        word_ratio_ar_en=[WORD_RATIO_LO, WORD_RATIO_HI], answer_f1_min=ANSWER_F1_MIN,
        script_purity=True, deictic_filter=True, anchor_header_filter=True,
        prompt_version=PROMPT_VERSION,
    )


# ======================================================================================
# Shared helpers for the question stages
# ======================================================================================
LANG_EN = {"ar": "Arabic (Modern Standard Arabic)", "en": "English"}
LANG_SHORT = {"ar": "Arabic", "en": "English"}

AR_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


def normalize_ar(s: str) -> str:
    s = AR_DIACRITICS_RE.sub("", str(s))
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ٱ", "ا"), ("ى", "ي"),
                 ("ة", "ه"), ("ؤ", "و"), ("ئ", "ي")):
        s = s.replace(a, b)
    return s


def norm_tokens(s: str, lang: str) -> list[str]:
    if lang == "ar":
        s = normalize_ar(s)
    s = unicodedata.normalize("NFKC", str(s)).casefold()
    return re.findall(r"[^\W_]+", s)


def trigrams(toks: list[str]) -> set:
    return {tuple(toks[i:i + 3]) for i in range(len(toks) - 2)}


def overlap_jaccard(query: str, evidence: str, lang: str) -> float:
    a = trigrams(norm_tokens(query, lang))
    b = trigrams(norm_tokens(evidence, lang))
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class EvidenceIndex:
    """Normalised full documents for the cross-document evidence-uniqueness check."""

    def __init__(self, docs: dict):
        self.norm = {}
        for did, d in docs.items():
            self.norm[did] = {lang: " " + " ".join(norm_tokens("\n".join(d[lang]), lang)) + " "
                              for lang in ("ar", "en")}

    def appears_elsewhere(self, doc_id: str, lang: str, text: str):
        ne = " " + " ".join(norm_tokens(text, lang)) + " "
        if not ne.strip():
            return None
        for other, d in self.norm.items():
            if other != doc_id and ne in d[lang]:
                return other
        return None


PRE_EN_RE = re.compile(
    r"^(?:(?:also|further|deeply|fully|strongly|once again|greatly|equally)\s+)?"
    r"(?:recalling|noting|taking note|taking into account|bearing in mind|having considered|"
    r"having examined|recognizing|welcoming|emphasizing|stressing|reaffirming|reiterating|"
    r"convinced|guided by|being aware|aware|alarmed|mindful|observing|acknowledging|"
    r"commending|deploring|regretting|expressing|adopts|adopted by|takes note|approved by|"
    r"endorsed by|transmitted by|submitted by|having regard)\b", re.I)
PRE_AR_RE = re.compile(r"^(?:وإذ|إذ|ولما|وبينما|حيث)\b|^(?:و|ف)?(?:إذ|لما)\b")


def is_preambular(text: str, lang: str) -> bool:
    t = str(text).strip()
    if lang == "ar":
        return bool(PRE_AR_RE.match(t))
    return bool(PRE_EN_RE.match(t))


# ---- v2 anchor rule: bare meeting headers / dates / places / list lead-ins ----
_MONTHS_EN = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_WEEKDAYS_EN = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
MEETING_EN_RE = re.compile(
    r"^(?:held\s+(?:at|in|on)\b|"
    r"the\s+(?:meeting|session)\s+(?:was\s+|is\s+)?(?:called to order|opened|commenced|resumed|adjourned|suspended|held)\b|"
    r"the\s+(?:opening|closing|\d+(?:st|nd|rd|th))\s+(?:plenary\s+|substantive\s+)?(?:meeting|session)\b|"
    r"(?:morning|afternoon|evening)\s+(?:meeting|session)\b)", re.I)
DATE_ONLY_EN_RE = re.compile(
    rf"^(?:{_WEEKDAYS_EN},?\s+)?(?:\d{{1,2}}\s+)?{_MONTHS_EN}\s+\d{{1,2}}(?:,)?\s+\d{{4}}"
    rf"(?:,?\s*\d{{1,2}}[:.]\d{{2}}\s*(?:a\.?m\.?|p\.?m\.?)?)?\.?$", re.I)
PLACE_DATE_EN_RE = re.compile(
    rf"^(?:New York|Geneva|Vienna|Nairobi|Rome|Paris|Addis Ababa|Headquarters|United Nations Headquarters),?\s+"
    rf"(?:\d{{1,2}}\s+)?{_MONTHS_EN}\s+\d{{4}}\.?$", re.I)
AR_MONTHS = (r"(?:يناير|فبراير|مارس|أبريل|إبريل|مايو|يونيو|يوليو|أغسطس|سبتمبر|أكتوبر|نوفمبر|ديسمبر|"
             r"كانون الثاني|شباط|آذار|نيسان|أيار|حزيران|تموز|آب|أيلول|تشرين الأول|تشرين الثاني|كانون الأول)")
AR_HEADER_RE = re.compile(
    r"^(?:افتتح(?:ت)?\s+(?:الجلسة|الاجتماع)|"
    r"دُ?عي(?:ت)?\s+(?:الجلسة|الاجتماع)\s+إلى\s+النظام|"
    r"عُ?قد(?:ت)?\s+(?:الجلسة|الاجتماع)|"
    r"معقود(?:ة)?\s+(?:في|بـ)\s|"
    r"بدأ(?:ت)?\s+(?:الجلسة|الاجتماع))")
DATE_ONLY_AR_RE = re.compile(
    rf"^(?:(?:الاثنين|الثلاثاء|الأربعاء|الخميس|الجمعة|السبت|الأحد)،?\s+)?"
    rf"(?:(?:نيويورك|جنيف|فيينا|نيروبي|روما|باريس|أديس أبابا|المقر)،?\s+)?"
    rf"(?:\d{{1,2}}\s+)?{AR_MONTHS}(?:/[^\s]+)?\s+\d{{4}}"
    rf"(?:،?\s*(?:الساعة\s+)?\d{{1,2}}[:.]\d{{2}}(?:\s*(?:صباحا|صباحاً|مساء|مساءً))?)?\.?$")


def is_anchor_header(text: str, lang: str) -> bool:
    """v2: reject bare meeting headers/dates/places and list lead-ins ending with ':'."""
    t = str(text).strip()
    if not t:
        return True
    if t.endswith(":") or t.endswith("："):
        return True
    if lang == "ar":
        return bool(AR_HEADER_RE.match(t) or DATE_ONLY_AR_RE.match(t))
    return bool(MEETING_EN_RE.match(t) or DATE_ONLY_EN_RE.match(t) or PLACE_DATE_EN_RE.match(t))


# ---- v2 deterministic script purity / deictic / answer agreement helpers ----
AR_PUNCT = set("؟،؛.,:;-/()%\"'")
_LATIN_RUN_RE = re.compile(r"[A-Za-z]+")
_ACRONYM_RE = re.compile(r"[A-Z]{2,8}")


def _is_ar_letter(ch: str) -> bool:
    o = ord(ch)
    return (0x0621 <= o <= 0x063A or 0x0641 <= o <= 0x064A or 0x066E <= o <= 0x066F
            or 0x0671 <= o <= 0x06D3 or 0x06D5 <= o <= 0x06EF or 0x06FA <= o <= 0x06FF
            or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF)


def _is_ar_diacritic(ch: str) -> bool:
    o = ord(ch)
    return (0x0610 <= o <= 0x061A or o == 0x0640 or 0x064B <= o <= 0x065F or o == 0x0670
            or 0x06D6 <= o <= 0x06ED)


def _is_any_digit(ch: str) -> bool:
    o = ord(ch)
    return ("0" <= ch <= "9") or (0x0660 <= o <= 0x0669) or (0x06F0 <= o <= 0x06F9)


def script_purity_ok(text: str, lang: str) -> bool:
    """v2 rule (f): strict script purity for the question in `lang`.

    Arabic: Arabic letters/diacritics, digits (ASCII or Arabic-Indic), whitespace and the punctuation
    ؟ ، ؛ . , : ; - / ( ) % " ' ; Latin only as standalone uppercase acronyms of 2-8 letters.
    English: Latin letters (any Latin script letter), ASCII digits/punctuation and whitespace only;
    no Arabic letters, CJK, Cyrillic, Thai, Greek, inverted punctuation or other non-ASCII characters.
    """
    s = str(text or "")
    if not s.strip():
        return False
    if lang == "en":
        has_latin = False
        for ch in s:
            if ch.isalpha():
                if "LATIN" not in unicodedata.name(ch, ""):
                    return False
                has_latin = True
            elif ch.isspace():
                continue
            elif 0x20 <= ord(ch) <= 0x7E:
                continue
            else:
                return False
        return has_latin
    covered = set()
    for m in _LATIN_RUN_RE.finditer(s):
        a, b = m.start(), m.end()
        before = s[a - 1] if a > 0 else " "
        after = s[b] if b < len(s) else " "
        if ((before.isspace() or before in AR_PUNCT) and (after.isspace() or after in AR_PUNCT)
                and _ACRONYM_RE.fullmatch(m.group(0))):
            covered.update(range(a, b))
    has_ar = False
    for i, ch in enumerate(s):
        if ch.isspace() or _is_any_digit(ch) or ch in AR_PUNCT:
            continue
        if _is_ar_letter(ch):
            has_ar = True
            continue
        if _is_ar_diacritic(ch):
            continue
        if i in covered:
            continue
        return False
    return has_ar


EN_DEICTIC_RE = re.compile(
    r"(?i)\b(?:this|that|these|those)\b|\bthe\s+(?:document|report|resolution|study|paper)\b")
AR_DEICTIC_RE = re.compile(
    r"(?<![\w])(?:وب|ول|فب|فل|[وفبل])?(?:هذا|هذه|هذان|ذلك|تلك)(?![\w])"
    r"|(?<![\w])(?:(?:[وفبك]?ال)|لل)(?:مذكور(?:ة)?|وثيقة|تقرير)(?![\w])")


def is_deictic(text: str, lang: str) -> bool:
    """v2 rule (g): reject English this/that/these/those/the document|report|resolution|study|paper
    and Arabic هذا هذه هذان ذلك تلك المذكور الوثيقة التقرير (including common attached clitics)."""
    if lang == "ar":
        return bool(AR_DEICTIC_RE.search(str(text or "")))
    return bool(EN_DEICTIC_RE.search(str(text or "")))


def answer_token_f1(a: str, b: str, lang: str) -> float:
    ta, tb = norm_tokens(a, lang), norm_tokens(b, lang)
    if not ta or not tb:
        return 0.0
    common = sum((Counter(ta) & Counter(tb)).values())
    if not common:
        return 0.0
    return 2.0 * common / (len(ta) + len(tb))


def dev_test_split(doc_id: str, dev_frac: float = 0.2) -> str:
    h = int(sha1_hex("split|" + doc_id)[:8], 16) % 10_000
    return "dev" if h < int(dev_frac * 10_000) else "test"


def origin_of(qa_id: str) -> str:
    return "ar" if int(sha1_hex(qa_id), 16) % 2 == 0 else "en"


def style_of(qa_id: str) -> str:
    return "natural" if int(sha1_hex(qa_id + "|style"), 16) % 2 == 0 else "keyword"


def draw_anchors(doc_id: str, n: int, round_idx: int, used: set) -> list[int]:
    rng = rng_for(SEED, "anchor", doc_id, round_idx)
    out = []
    for q in range(4):
        lo, hi = (q * n) // 4, ((q + 1) * n) // 4
        pool = [i for i in range(lo, hi) if i not in used]
        if len(pool) <= ANCHORS_PER_QUARTILE:
            pick = pool
        else:
            pick = rng.sample(pool, ANCHORS_PER_QUARTILE)
        out.extend(sorted(pick))
    return out


def load_docs_sentences():
    sents = pd.read_parquet(UNPC / "sentences.parquet")
    sel = json.loads((UNPC / "selection.json").read_text(encoding="utf-8"))
    grouped = {k: g.sort_values("sent_idx") for k, g in sents.groupby(["doc_id", "lang"])}
    docs = {}
    for d in sel["docs"]:
        did = d["doc_id"]
        docs[did] = dict(meta=d,
                         ar=grouped[(did, "ar")]["text"].tolist(),
                         en=grouped[(did, "en")]["text"].tolist())
    return sents, sel, docs


def load_sent_tokens(sents: pd.DataFrame) -> dict:
    cache = WORK / "sent_tokens.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        if len(df) == len(sents) // 2:
            return {(r.doc_id, int(r.sent_idx)): (int(r.tok_ar), int(r.tok_en)) for r in df.itertuples()}
    ar = sents[sents.lang == "ar"].sort_values(["doc_id", "sent_idx"]).reset_index(drop=True)
    en = sents[sents.lang == "en"].sort_values(["doc_id", "sent_idx"]).reset_index(drop=True)
    assert (ar.doc_id.values == en.doc_id.values).all() and (ar.sent_idx.values == en.sent_idx.values).all()
    print("tokenising sentences with", TOKENIZER_NAME, "…", flush=True)
    counts = count_tokens_pairs(list(zip(en.text.tolist(), ar.text.tolist())))
    df = pd.DataFrame(dict(doc_id=ar.doc_id, sent_idx=ar.sent_idx,
                           tok_en=[c[0] for c in counts], tok_ar=[c[1] for c in counts]))
    write_parquet(df, cache)
    return {(r.doc_id, int(r.sent_idx)): (int(r.tok_ar), int(r.tok_en)) for r in df.itertuples()}


def make_round_candidates(sel: dict, docs: dict, sent_tok: dict, round_idx: int,
                          used_anchors: dict) -> tuple[list[dict], list[dict]]:
    """Draw anchors for one round and apply the anchor-level rules (tokens 12-60 both, not preambular)."""
    ok, rejected = [], []
    for d in sel["docs"]:
        did = d["doc_id"]
        n = len(docs[did]["en"])
        anchors = draw_anchors(did, n, round_idx, used_anchors[did])
        used_anchors[did].update(anchors)
        for i in anchors:
            qa_id = f"unpc:{int(d['doc_seq']):03d}:s{i:05d}"
            prov = "generated_ar" if origin_of(qa_id) == "ar" else "generated_en"
            tok_ar, tok_en = sent_tok[(did, i)]
            c = dict(qa_id=qa_id, doc_id=did, doc_seq=int(d["doc_seq"]), sent_idx=int(i),
                     origin=origin_of(qa_id), provenance=prov, style=style_of(qa_id),
                     query_style=style_of(qa_id), tok_ar=tok_ar, tok_en=tok_en, round=round_idx)
            if not (ANCHOR_TOK_LO <= tok_ar <= ANCHOR_TOK_HI and ANCHOR_TOK_LO <= tok_en <= ANCHOR_TOK_HI):
                c["outcome"] = "rejected_anchor_tokens"
                rejected.append(c)
            elif (is_preambular(docs[did]["ar"][i], "ar") or is_preambular(docs[did]["en"][i], "en")):
                c["outcome"] = "rejected_preambular"
                rejected.append(c)
            elif (is_anchor_header(docs[did]["ar"][i], "ar") or is_anchor_header(docs[did]["en"][i], "en")):
                c["outcome"] = "rejected_anchor_header"
                rejected.append(c)
            else:
                ok.append(c)
    return ok, rejected


# ======================================================================================
# Prompts and response validation
# ======================================================================================
def fmt_window(doc: dict, i: int, lang: str) -> tuple[str, int]:
    lo = max(0, i - CONTEXT_WINDOW)
    hi = min(len(doc[lang]), i + CONTEXT_WINDOW + 1)
    lines = [f"[{k}] {doc[lang][j]}" for k, j in enumerate(range(lo, hi), start=1)]
    return "\n".join(lines), i - lo + 1


def prompt_fact(items: list[tuple[str, str]]) -> str:
    body = "\n".join(f"{k}. [{LANG_SHORT[lang]}] {text}" for k, (lang, text) in enumerate(items, 1))
    return (
        "You are screening sentences from United Nations documents for question writing.\n"
        "A sentence is FACT-BEARING if it contains at least one concrete, verifiable piece of information: "
        "a named entity (organisation, country, person, body, place), a number, a date, a decision, an "
        "obligation, a definition, or a specific action taken. A sentence is NOT fact-bearing if it is merely "
        "procedural, ceremonial, a heading, a list of speakers, a generic aspiration, or carries no specific "
        "information. Bare meeting headers, dates or places (for example \"Held at Headquarters, New York, "
        "on ...\" or \"The meeting was called to order at ...\") and list lead-ins ending with ':' are NOT "
        "fact-bearing.\n\n"
        f"Candidate sentences:\n{body}\n\n"
        "Return only a JSON object listing the numbers of the fact-bearing sentences: "
        "{\"fact_bearing\": [1, 3]}"
    )


def _style_phrase(style: str) -> str:
    return "a natural question" if style == "natural" else "a keyword phrase (3-8 words, no question mark)"


def prompt_generate(doc: dict, c: dict) -> str:
    lang = c["origin"]
    win, k = fmt_window(doc, c["sent_idx"], lang)
    anchor = doc[lang][c["sent_idx"]]
    script_rule = ("- Write only in Arabic script: no Latin letters, except standalone uppercase acronyms of "
                   "2-8 letters such as UN, UNHCR or OHCHR; no other script.\n" if lang == "ar" else
                   "- Write only in English (Latin script); no Arabic or other scripts.\n")
    return (
        f"Below is an excerpt from a United Nations document in {LANG_EN[lang]}. Each sentence is numbered. "
        f"The anchor sentence is [{k}].\n\n"
        f"Excerpt:\n{win}\n\n"
        f"Anchor sentence [{k}]: {anchor}\n\n"
        "Write ONE search query that a real user could type to find the information in the anchor sentence.\n"
        "Rules:\n"
        "- The query must be answerable from the anchor sentence alone.\n"
        "- Do not copy more than 3 consecutive words from the anchor sentence.\n"
        "- The question must not assume any fact that is not stated in the evidence sentence.\n"
        "- Never refer to 'this', 'that', 'the document', 'the report', or 'the study'.\n"
        "- Name the specific subject (organisation, topic, year) so the passage can be identified among "
        "thousands of UN documents.\n"
        "- Use only the requested language and script.\n"
        + script_rule +
        "- Do not mention document symbols (such as A/RES/... or S/...).\n"
        f"- Write the query in {LANG_EN[lang]}.\n"
        f"- Style: {_style_phrase(c['style'])}.\n\n"
        "Return only a JSON object with two keys: {\"query\": \"...\", \"answer\": \"...\"} where \"answer\" is the "
        f"short answer found in the anchor sentence, written in {LANG_EN[lang]}."
    )


def prompt_adapt(doc: dict, c: dict, origin_query: str, answer: str) -> str:
    tlang = "en" if c["origin"] == "ar" else "ar"
    win, k = fmt_window(doc, c["sent_idx"], tlang)
    anchor = doc[tlang][c["sent_idx"]]
    ans_line = f"Answer to the original query: {answer}\n" if answer.strip() else ""
    script_rule = ("- Write only in Arabic script: no Latin letters, except standalone uppercase acronyms of "
                   "2-8 letters such as UN, UNHCR or OHCHR; no other script (never هذا/هذه/ذلك/تلك/الوثيقة/التقرير).\n"
                   if tlang == "ar" else
                   "- Write only in English (Latin script); no Arabic or other scripts; never 'this'/'that'/"
                   "'the document'/'the report'/'the study'.\n")
    return (
        f"Original query ({LANG_EN[c['origin']]}): {origin_query}\n"
        f"{ans_line}\n"
        f"Below is the same excerpt of the United Nations document, in {LANG_EN[tlang]}. Each sentence is "
        f"numbered. The matching anchor sentence is [{k}].\n\n"
        f"Excerpt:\n{win}\n\n"
        f"Anchor sentence [{k}]: {anchor}\n\n"
        f"Express the same information need in {LANG_EN[tlang]}, naturally, as a native speaker would search. "
        "This must not be a literal word-for-word translation.\n"
        "Rules:\n"
        "- Keep named entities (names, numbers, dates) accurate.\n"
        "- The question must not assume any fact that is not stated in the anchor sentence.\n"
        "- Name the specific subject (organisation, topic, year) so the passage can be identified among "
        "thousands of UN documents.\n"
        "- Use only the requested language and script.\n"
        + script_rule +
        f"- The query must be answerable from the provided {LANG_SHORT[tlang]} anchor sentence [{k}].\n"
        "- Do not copy more than 3 consecutive words from it.\n"
        "- Do not mention document symbols (such as A/RES/... or S/...).\n"
        f"- Style: {_style_phrase(c['style'])}.\n\n"
        "Return only a JSON object with one key: {\"query\": \"...\"}"
    )


def prompt_verify_answer(doc: dict, c: dict, lang: str, query: str) -> str:
    win, _ = fmt_window(doc, c["sent_idx"], lang)
    return (
        f"Excerpt from a United Nations document in {LANG_EN[lang]} (each sentence is numbered):\n{win}\n\n"
        f"Query: {query}\n\n"
        "Answer the query using ONLY the excerpt. Find the single sentence that contains the answer and give "
        "its number from the excerpt above. If the excerpt does not contain the answer, set "
        "evidence_sentence_index to null and answer to an empty string.\n"
        "Return only a JSON object with the short answer and the sentence number: "
        "{\"answer\": \"<short answer>\", \"evidence_sentence_index\": <number or null>}"
    )


def prompt_same_answer(question: str, ref_answer: str, cand_answer: str, ref_lang: str, cand_lang: str) -> str:
    return (
        f"Question: {question}\n"
        f"Reference answer ({LANG_EN[ref_lang]}): {ref_answer}\n"
        f"Candidate answer ({LANG_EN[cand_lang]}): {cand_answer}\n\n"
        "Do the two answers give the same answer to the question (same fact, entity, number or date; an "
        "Arabic-English translation of the same answer counts as the same)? Answer \"yes\" or \"no\".\n"
        "Return only a JSON object: {\"answer\": \"yes\" or \"no\"}"
    )


def prompt_presupposition(doc: dict, c: dict, lang: str, query: str) -> str:
    win, _ = fmt_window(doc, c["sent_idx"], lang)
    return (
        f"Passage from a United Nations document in {LANG_EN[lang]} (each sentence is numbered):\n{win}\n\n"
        f"Question: {query}\n\n"
        "Does the question assume facts that are not stated in the passage? Answer \"yes\" if the question "
        "takes for granted any fact (a name, number, date, event, law, decision or action) that is not stated "
        "in the passage; answer \"no\" if everything the question presumes is stated in the passage.\n"
        "Return only a JSON object: {\"answer\": \"yes\" or \"no\"}"
    )


def prompt_specificity(doc: dict, c: dict, lang: str, query: str) -> str:
    win, _ = fmt_window(doc, c["sent_idx"], lang)
    return (
        f"Passage from a United Nations document in {LANG_EN[lang]} (each sentence is numbered):\n{win}\n\n"
        f"Question: {query}\n\n"
        "Would this question identify this passage among thousands of different UN documents? Answer \"no\" if "
        "the question is generic or refers to 'the document', 'the report' or 'the meeting' without naming the "
        "specific organisation, country, topic or year, or if it could match many different documents; answer "
        "\"yes\" if its named subject is specific enough to pick out this passage.\n"
        "Return only a JSON object: {\"answer\": \"yes\" or \"no\"}"
    )


def prompt_arabic_fluency(query: str) -> str:
    return (
        "Is this a fluent, grammatical Modern Standard Arabic search query? Answer \"yes\" if it is fluent, "
        "grammatical, meaningful Modern Standard Arabic with no garbled or mistranslated words; answer \"no\" "
        "otherwise.\n"
        f"Query: {query}\n\n"
        "Return only a JSON object: {\"answer\": \"yes\" or \"no\"}"
    )


def prompt_backtranslate(query: str, src_lang: str, tgt_lang: str) -> str:
    return (
        f"Translate the following search query from {LANG_EN[src_lang]} into {LANG_EN[tgt_lang]} faithfully, "
        "keeping names, numbers and dates accurate.\n"
        f"Query: {query}\n\n"
        "Return only a JSON object: {\"translation\": \"...\"}"
    )


def prompt_faithful(origin_lang: str, adapted_lang: str, origin_query: str, adapted_query: str,
                    backtranslation: str) -> str:
    return (
        "Compare the original query and the adapted query below.\n"
        f"Original query ({LANG_EN[origin_lang]}): {origin_query}\n"
        f"Adapted query ({LANG_EN[adapted_lang]}): {adapted_query}\n"
        f"Back-translation of the adapted query into {LANG_EN[origin_lang]}: {backtranslation}\n\n"
        "Does the adapted query express the same information need as the original query? Ignore differences in "
        "wording and style; answer \"no\" if it changes the meaning, drops a key entity, or asks for different "
        "information. Answer \"yes\" or \"no\".\n"
        "Return only a JSON object: {\"answer\": \"yes\" or \"no\"}"
    )


def parse_json_obj(text):
    if not isinstance(text, str):
        return None
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[A-Za-z0-9_]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    start = t.find("{")
    while start != -1:
        depth, instr, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if instr:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    instr = False
                continue
            if ch == '"':
                instr = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start:i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        pass
                    break
        start = t.find("{", start + 1)
    return None


def valid_fact(obj, n_items: int):
    if not isinstance(obj, dict):
        return None
    fb = obj.get("fact_bearing")
    if not isinstance(fb, list):
        return None
    out = set()
    for x in fb:
        if isinstance(x, bool):
            continue
        if isinstance(x, int):
            out.add(x)
        elif isinstance(x, str) and x.strip().isdigit():
            out.add(int(x.strip()))
    return {"fact_bearing": sorted(i for i in out if 1 <= i <= n_items)}


def valid_gen(obj):
    if not isinstance(obj, dict):
        return None
    q, a = obj.get("query"), obj.get("answer")
    if not _nonempty(q) or not _nonempty(a):
        return None
    return {"query": q.strip(), "answer": a.strip()}


def valid_adapt(obj):
    if not isinstance(obj, dict):
        return None
    q = obj.get("query")
    if not _nonempty(q):
        return None
    return {"query": q.strip()}


def _parse_index(idx):
    if isinstance(idx, bool):
        return None
    if isinstance(idx, int):
        return idx
    if isinstance(idx, float) and idx.is_integer():
        return int(idx)
    if isinstance(idx, str) and idx.strip().lstrip("-").isdigit():
        return int(idx.strip())
    return None


def valid_verify_answer(obj):
    if not isinstance(obj, dict):
        return None
    ans = obj.get("answer")
    if not isinstance(ans, str):
        return None
    idx = _parse_index(obj.get("evidence_sentence_index"))
    if idx is not None and not ans.strip():
        return None
    return {"answer": ans.strip(), "index": idx}


def valid_yes_no(obj):
    if not isinstance(obj, dict):
        return None
    v = obj.get("answer")
    if isinstance(v, bool):
        return {"yes": v}
    if isinstance(v, str):
        s = v.strip().strip(".").strip('"').strip("'").lower()
        if s in ("yes", "true", "y"):
            return {"yes": True}
        if s in ("no", "false", "n"):
            return {"yes": False}
    return None


def valid_translation(obj):
    if not isinstance(obj, dict):
        return None
    t = obj.get("translation")
    if not _nonempty(t):
        return None
    return {"translation": t.strip()}


def _nonempty(x) -> bool:
    return isinstance(x, str) and bool(x.strip())


# ======================================================================================
# LLM backends (cache every call on disk, keyed by prompt hash)
# ======================================================================================
def cache_key(model_id: str, temperature: float, max_new_tokens: int, nonce: int, prompt: str) -> str:
    return sha1_hex(f"{model_id}|{temperature}|{max_new_tokens}|{nonce}|{prompt}")[:32]


def append_usage(rows: list[dict]):
    if not rows:
        return
    with open(UNPC / "llm_usage.jsonl", "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------- runtime stats, GPU memory, progress logging (question stage) ----------------
STATS_LOCK = threading.Lock()
STAGE_STATS: dict = {}      # tag -> dict(model, calls, prompt_tokens, completion_tokens, seconds)
LOAD_STATS: dict = {}       # model_id -> seconds spent loading the weights (sum over loads)
GPU_INFO: dict = dict(name=None, total_gb=None, by_model={})
PROGRESS: dict = dict(n=0, next=50, every=50, t0=None, by_tag=Counter(), path=None)


def stats_reset_progress():
    PROGRESS.update(n=0, next=50, t0=time.time(), by_tag=Counter(), path=UNPC / "progress.log")


def record_calls(model_id: str, tag: str, calls: int, prompt_tokens: int, completion_tokens: int, seconds: float):
    if calls <= 0:
        return
    msg = None
    with STATS_LOCK:
        st = STAGE_STATS.setdefault(tag, dict(model=model_id, calls=0, prompt_tokens=0,
                                              completion_tokens=0, seconds=0.0))
        st["calls"] += int(calls)
        st["prompt_tokens"] += int(prompt_tokens)
        st["completion_tokens"] += int(completion_tokens)
        st["seconds"] += float(seconds)
        PROGRESS["n"] += int(calls)
        PROGRESS["by_tag"][tag] += int(calls)
        if PROGRESS["n"] >= PROGRESS["next"]:
            elapsed = time.time() - (PROGRESS["t0"] or time.time())
            rate = (f", {PROGRESS['n'] / elapsed:.2f} calls/s = {PROGRESS['n'] * 3600 / elapsed:.0f} calls/h"
                    if elapsed >= 1.0 else "")
            msg = (f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] progress: {PROGRESS['n']} new LLM calls this session "
                   f"(by tag {dict(PROGRESS['by_tag'])}), elapsed {elapsed:.1f} s{rate}")
            while PROGRESS["next"] <= PROGRESS["n"]:
                PROGRESS["next"] += PROGRESS["every"]
    if msg:
        print(msg, flush=True)
        with open(PROGRESS["path"], "a", encoding="utf-8") as f:
            f.write(msg + "\n")


def record_gpu_memory(model_id: str, torch_mod):
    try:
        if not torch_mod.cuda.is_available():
            return
        alloc = torch_mod.cuda.max_memory_allocated() / 1024 ** 3
        resv = torch_mod.cuda.max_memory_reserved() / 1024 ** 3
        props = torch_mod.cuda.get_device_properties(0)
        with STATS_LOCK:
            GPU_INFO["name"] = props.name
            GPU_INFO["total_gb"] = round(props.total_memory / 1024 ** 3, 2)
            cur = GPU_INFO["by_model"].get(model_id) or dict(peak_alloc_gb=0.0, peak_reserved_gb=0.0)
            cur["peak_alloc_gb"] = round(max(cur["peak_alloc_gb"], alloc), 2)
            cur["peak_reserved_gb"] = round(max(cur["peak_reserved_gb"], resv), 2)
            GPU_INFO["by_model"][model_id] = cur
    except Exception:
        pass


class LLMBackend:
    kind = "base"

    def __init__(self, model_id: str):
        self.model_id = model_id

    def _call_batch(self, prompts: list[str], temperature: float, max_new_tokens: int, tag: str = ""):
        raise NotImplementedError

    def generate_many(self, prompts: list[str], temperature: float, max_new_tokens: int,
                      tag: str = "", nonce: int = 0) -> list[str]:
        out: list = [None] * len(prompts)
        miss_idx, miss_prompts, miss_keys = [], [], []
        for i, p in enumerate(prompts):
            k = cache_key(self.model_id, temperature, max_new_tokens, nonce, p)
            f = CACHE_DIR / f"{k}.json"
            if f.exists():
                try:
                    out[i] = json.loads(f.read_text(encoding="utf-8"))["text"]
                    continue
                except Exception:
                    pass
            miss_idx.append(i)
            miss_prompts.append(p)
            miss_keys.append(k)
        if miss_prompts:
            print(f"  [{tag}] {len(prompts)} prompts: {len(prompts) - len(miss_prompts)} cached, "
                  f"{len(miss_prompts)} new LLM calls", flush=True)
            res = self._call_batch(miss_prompts, temperature, max_new_tokens, tag=tag)
            usage_rows = []
            for i, p, k, (text, usage, secs) in zip(miss_idx, miss_prompts, miss_keys, res):
                rec = dict(model=self.model_id, backend=self.kind, tag=tag, temperature=temperature,
                           max_new_tokens=max_new_tokens, nonce=nonce, prompt_sha1=sha1_hex(p),
                           prompt_chars=len(p), text=text, usage=usage, seconds=round(secs, 3))
                tmp = CACHE_DIR / f"{k}.json.tmp"
                tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                tmp.replace(CACHE_DIR / f"{k}.json")
                usage_rows.append(dict(ts=time.strftime("%Y-%m-%dT%H:%M:%S"), model=self.model_id,
                                       backend=self.kind, tag=tag, temperature=temperature,
                                       prompt_sha1=rec["prompt_sha1"], usage=usage,
                                       seconds=round(secs, 3), cached=False))
                out[i] = text
            append_usage(usage_rows)
        return out


class ApiBackend(LLMBackend):
    """OpenAI-compatible chat completions API. The key is read from an env var and never printed."""
    kind = "api"

    def __init__(self, model_id: str, base_url: str, key_env: str, workers: int = 4, timeout: int = 300):
        super().__init__(model_id)
        self.base_url = base_url.rstrip("/")
        self.key_env = key_env
        self.workers = max(1, workers)
        self.timeout = timeout
        if not os.environ.get(key_env):
            raise SystemExit(f"environment variable {key_env} is not set (the API key is read from it, never printed)")
        self._key = os.environ[key_env]

    def _one(self, prompt: str, temperature: float, max_new_tokens: int):
        import requests
        url = f"{self.base_url}/chat/completions"
        payload = dict(model=self.model_id, temperature=temperature, max_tokens=max_new_tokens,
                       messages=[{"role": "user", "content": prompt}])
        last_err = None
        for attempt in range(3):
            t0 = time.time()
            try:
                r = requests.post(url, json=payload, timeout=self.timeout, headers={
                    "Authorization": "Bearer " + self._key, "Content-Type": "application/json"})
                if r.status_code >= 400:
                    last_err = f"HTTP {r.status_code}: {r.text[:300]}"
                    if r.status_code in (429, 500, 502, 503, 504):
                        time.sleep(5 * (attempt + 1))
                        continue
                    raise RuntimeError(last_err)
                j = r.json()
                txt = j["choices"][0]["message"]["content"]
                usage = j.get("usage") or {}
                return txt, usage, time.time() - t0
            except RuntimeError:
                raise
            except Exception as e:  # network error
                last_err = repr(e)
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"API call failed: {last_err}")

    def _call_batch(self, prompts, temperature, max_new_tokens, tag=""):
        from concurrent.futures import ThreadPoolExecutor
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=self.workers) as ex:
            res = list(ex.map(lambda p: self._one(p, temperature, max_new_tokens), prompts))
        secs = time.time() - t0
        record_calls(self.model_id, tag, len(prompts),
                     sum(int((r[1] or {}).get("prompt_tokens") or 0) for r in res),
                     sum(int((r[1] or {}).get("completion_tokens") or 0) for r in res), secs)
        return res


class HFBackend(LLMBackend):
    """Local transformers backend: bf16 (or 4-bit NF4), left padding, chat template, OOM batch-size back-off.

    Weights are loaded lazily on first use and only one model stays on the GPU: loading a model
    unloads every other live HFBackend (generator + verifier in bf16 exceed a 47GB MIG slice).
    load_in_4bit=True quantises linear layers with bitsandbytes NF4 (14B-class needs ~9-12 GB).
    If the shared MIG slice is busy, load() waits for the configured free-memory threshold and
    retries instead of failing or falling back to smaller models.
    """
    kind = "hf"
    _live: dict = {}

    def __init__(self, model_id: str, dtype: str = "bfloat16", batch_size: int = 8,
                 load_in_4bit: bool = False, min_free_gb: float = 0.0):
        super().__init__(model_id)
        self.dtype_name = dtype
        self.load_in_4bit = bool(load_in_4bit)
        self.batch_size = max(1, int(batch_size))
        self.batch_size_changes: list = []
        self.min_free_gb = float(min_free_gb or 0.0)
        self._model = None
        self._tok = None
        self._device = None
        self.torch_mod = None
        self.use_chat = False

    def _wait_for_free_gpu(self, torch, need_gb: float):
        if need_gb <= 0:
            return torch.cuda.mem_get_info()
        announced = False
        while True:
            free_b, total_b = torch.cuda.mem_get_info()
            if free_b >= need_gb * 1024 ** 3:
                if announced:
                    print(f"[hf] {free_b / 1024 ** 3:.1f} GB free now; loading {self.model_id}", flush=True)
                return free_b, total_b
            print(f"[hf] waiting for GPU memory for {self.model_id}: {free_b / 1024 ** 3:.1f} GB free, "
                  f"need {need_gb:.1f} GB (retry in 60 s)", flush=True)
            announced = True
            time.sleep(60)

    def load(self):
        if self._model is not None:
            return
        import gc
        import torch
        if not torch.cuda.is_available():
            raise SystemExit("HF backend needs a CUDA GPU but torch.cuda.is_available() is False")
        if self.dtype_name == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise SystemExit("bfloat16 is not supported on this GPU; pass --dtype float16")
        for other_id, ob in list(HFBackend._live.items()):
            if other_id != self.model_id and ob._model is not None:
                print(f"[hf] unloading {other_id} from GPU to make room for {self.model_id}", flush=True)
                ob.unload()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        need_gb = self.min_free_gb
        free_b, total_b = self._wait_for_free_gpu(torch, need_gb)
        mode = f"{self.dtype_name}, 4bit-nf4" if self.load_in_4bit else self.dtype_name
        print(f"[hf] loading {self.model_id} ({mode}, batch_size={self.batch_size}) on "
              f"{torch.cuda.get_device_name(0)}: {total_b / 1024 ** 3:.1f} GB total, "
              f"{free_b / 1024 ** 3:.1f} GB free", flush=True)
        if self.load_in_4bit and free_b < 10 * 1024 ** 3:
            print(f"WARNING: only {free_b / 1024 ** 3:.1f} GB GPU memory free; a 4-bit 14B/12B model needs "
                  f"~9-12 GB and may OOM if another tenant shares the slice", flush=True)
        from transformers import AutoModelForCausalLM, AutoTokenizer
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(self.model_id)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if self.load_in_4bit:
            import importlib.util
            if importlib.util.find_spec("bitsandbytes") is None:
                raise SystemExit("--load-in-4bit needs bitsandbytes: pip install --user bitsandbytes==0.46.1")
            if importlib.util.find_spec("accelerate") is None:
                raise SystemExit("--load-in-4bit needs accelerate (for device_map): pip install --user accelerate==1.10.1")
            from transformers import BitsAndBytesConfig
        attempts = 0
        while True:
            try:
                if self.load_in_4bit:
                    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                             bnb_4bit_compute_dtype=getattr(torch, self.dtype_name),
                                             bnb_4bit_use_double_quant=True)
                    model = AutoModelForCausalLM.from_pretrained(self.model_id, quantization_config=bnb,
                                                                 device_map={"": 0})
                else:
                    model = AutoModelForCausalLM.from_pretrained(self.model_id,
                                                                 torch_dtype=getattr(torch, self.dtype_name))
                    model.to("cuda")
                break
            except RuntimeError as e:
                msg = str(e).lower()
                if "out of memory" not in msg and "nvml_success" not in msg:
                    raise
                del e
                gc.collect()
                torch.cuda.empty_cache()
                if self.min_free_gb <= 0 or attempts >= 6:
                    raise SystemExit(
                        f"ERROR: not enough free GPU memory to load {self.model_id} "
                        f"({'4-bit' if self.load_in_4bit else self.dtype_name}; had "
                        f"{free_b / 1024 ** 3:.1f} GB free). Free the MIG slice or wait until it is idle, "
                        f"then rerun (cached calls are kept).") from None
                attempts += 1
                need_gb += 2.0
                print(f"[hf] load OOM for {self.model_id}; raising the free-memory threshold to "
                      f"{need_gb:.1f} GB and retrying", flush=True)
                free_b, total_b = self._wait_for_free_gpu(torch, need_gb)
                time.sleep(10)
        model.eval()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        secs = time.time() - t0
        self.torch_mod = torch
        self._tok, self._model = tok, model
        self._device = torch.device("cuda")
        self.use_chat = bool(getattr(tok, "chat_template", None))
        LOAD_STATS[self.model_id] = round(LOAD_STATS.get(self.model_id, 0.0) + secs, 2)
        print(f"[hf] loaded {self.model_id} in {secs:.1f} s; weights {torch.cuda.memory_allocated() / 1024 ** 3:.1f} GB"
              + (" (4-bit NF4)" if self.load_in_4bit else "")
              + f"; pad_token={tok.pad_token!r} padding_side={tok.padding_side}", flush=True)
        record_gpu_memory(self.model_id, torch)
        HFBackend._live[self.model_id] = self

    def unload(self):
        if self._model is None:
            return
        import gc
        self._model = None
        self._tok = None
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except Exception:
            pass
        HFBackend._live.pop(self.model_id, None)

    def _fmt(self, p: str) -> str:
        if self.use_chat:
            return self._tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                 add_generation_prompt=True)
        return p

    def _run_batch(self, batch_prompts, temperature, max_new_tokens):
        torch = self.torch_mod
        texts = [self._fmt(p) for p in batch_prompts]
        enc = self._tok(texts, return_tensors="pt", padding=True)
        enc = {k: v.to(self._device) for k, v in enc.items()}
        pad_id = self._tok.pad_token_id
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=pad_id)
        if temperature and temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=0.95)
        else:
            kw.update(do_sample=False)
        t0 = time.time()
        with torch.inference_mode():
            gen = self._model.generate(**enc, **kw)
        torch.cuda.synchronize()
        secs = time.time() - t0
        in_len = enc["input_ids"].shape[1]
        res = []
        for j in range(len(batch_prompts)):
            new = gen[j][in_len:]
            n_new = int((new != pad_id).sum()) if pad_id is not None else int(len(new))
            txt = self._tok.decode(new, skip_special_tokens=True)
            res.append((txt, {"prompt_tokens": int(enc["attention_mask"][j].sum()), "completion_tokens": n_new}))
        del enc, gen
        return res, secs

    def _call_batch(self, prompts, temperature, max_new_tokens, tag=""):
        self.load()
        torch = self.torch_mod
        outs = []
        i = 0
        while i < len(prompts):
            bs = min(self.batch_size, len(prompts) - i)
            batch = prompts[i:i + bs]
            try:
                res, secs = self._run_batch(batch, temperature, max_new_tokens)
            except RuntimeError as e:
                msg = str(e).lower()
                # torch 2.5's OOM diagnostic on MIG can raise an NVML/CUDACachingAllocator assert
                # instead of "CUDA out of memory"; treat it as OOM so the batch back-off applies.
                if "out of memory" not in msg and "nvml_success" not in msg:
                    raise
                del e
                torch.cuda.empty_cache()
                if self.batch_size <= 1:
                    raise RuntimeError(f"CUDA OOM even with batch_size=1 on {self.model_id} "
                                       f"(max_new_tokens={max_new_tokens})") from None
                new_bs = max(1, self.batch_size // 2)
                print(f"WARNING: CUDA OOM on {self.model_id} with batch_size={self.batch_size} "
                      f"(max_new_tokens={max_new_tokens}) -> backing off to {new_bs}", flush=True)
                self.batch_size_changes.append(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), model=self.model_id,
                                                    old=self.batch_size, new=new_bs,
                                                    max_new_tokens=max_new_tokens, tag=tag))
                self.batch_size = new_bs
                continue
            record_calls(self.model_id, tag, len(batch),
                         sum(r[1]["prompt_tokens"] for r in res),
                         sum(r[1]["completion_tokens"] for r in res), secs)
            record_gpu_memory(self.model_id, torch)
            outs.extend((txt, usage, secs / max(1, len(batch))) for txt, usage in res)
            i += bs
        return outs


def _stub_answer(p: str) -> str:
    if p.startswith("You are screening"):
        nums = [int(n) for n in re.findall(r"^(\d+)\. \[", p, flags=re.M)]
        return json.dumps({"fact_bearing": nums})
    if "Does the question assume facts that are not stated in the passage?" in p:
        return json.dumps({"answer": "no"})
    if "Would this question identify this passage among thousands" in p:
        return json.dumps({"answer": "yes"})
    if p.startswith("Is this a fluent, grammatical Modern Standard Arabic search query?"):
        return json.dumps({"answer": "yes"})
    if p.startswith("Translate the following search query"):
        qm = re.search(r"\nQuery: (.*)\n", p)
        return json.dumps({"translation": (qm.group(1) if qm else "query")}, ensure_ascii=False)
    if p.startswith("Compare the original query and the adapted query"):
        return json.dumps({"answer": "yes"})
    if p.lstrip().startswith("Question:"):
        return json.dumps({"answer": "yes"})
    if p.startswith("Excerpt from a United Nations document"):
        qm = re.search(r"\nQuery: (.*)\n", p)
        qt = set(norm_tokens(qm.group(1) if qm else "", "en")) | set(norm_tokens(qm.group(1) if qm else "", "ar"))
        best, bi, best_line = 0, None, ""
        for m in re.finditer(r"^\[(\d+)\] (.*)$", p, flags=re.M):
            st = set(norm_tokens(m.group(2), "en")) | set(norm_tokens(m.group(2), "ar"))
            sc = len(qt & st)
            if sc > best:
                best, bi, best_line = sc, int(m.group(1)), m.group(2)
        ans = " ".join(re.findall(r"[^\W\d_]+", best_line)[:3]) if best_line else ""
        return json.dumps({"answer": ans, "evidence_sentence_index": bi}, ensure_ascii=False)
    m = re.search(r"^Anchor sentence \[\d+\]: (.*)$", p, flags=re.M)
    anchor = m.group(1) if m else ""
    is_ar = ("Write the query in Arabic" in p) or ("Express the same information need in Arabic" in p)
    words = [w for w in re.findall(r"[^\W\d_]{3,}", anchor)]
    tail = " ".join(words[:3]) if len(words) >= 3 else ("التنمية المستدامة" if is_ar else "sustainable development")
    if p.startswith("Original query"):
        if "keyword phrase" in p:
            q = ("تمويل " + tail) if is_ar else ("financing " + tail)
        else:
            q = ("يرجى تقديم معلومات عن " + tail) if is_ar else ("please provide information about " + tail)
        return json.dumps({"query": q}, ensure_ascii=False)
    if "keyword phrase" in p:
        q = ("تمويل " + tail) if is_ar else ("financing " + tail)
    else:
        q = ("يرجى تقديم معلومات عن " + tail) if is_ar else ("please provide information about " + tail)
    ans = ("معلومات" if is_ar else "information")
    return json.dumps({"query": q, "answer": ans}, ensure_ascii=False)


class StubBackend(LLMBackend):
    """Deterministic fake 'LLM' for plumbing smoke tests only (never use for released artifacts)."""
    kind = "stub"

    def __init__(self):
        super().__init__("stub")

    def _call_batch(self, prompts, temperature, max_new_tokens, tag=""):
        t0 = time.time()
        outs = []
        for p in prompts:
            txt = _stub_answer(p)
            outs.append((txt, {"prompt_tokens": len(p) // 4, "completion_tokens": len(txt) // 4},
                         time.time() - t0))
        record_calls(self.model_id, tag, len(prompts),
                     sum(o[1]["prompt_tokens"] for o in outs),
                     sum(o[1]["completion_tokens"] for o in outs), time.time() - t0)
        return outs


def gpu_min_free_gb(args) -> float:
    v = getattr(args, "gpu_min_free_gb", None)
    if v is not None:
        return max(0.0, float(v))
    return 12.0 if getattr(args, "load_in_4bit", False) else 34.0


def make_backend(args):
    if args.backend == "stub":
        print("WARNING: stub backend — outputs are NOT real LLM generations; use only for plumbing tests")
        return StubBackend()
    if args.backend == "api":
        base = args.api_base or os.environ.get("UNPC_API_BASE", "https://api.openai.com/v1")
        return ApiBackend(args.gen_model, base, args.api_key_env, workers=args.workers)
    return HFBackend(args.gen_model, dtype=args.dtype, batch_size=args.batch_size,
                     load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
                     min_free_gb=gpu_min_free_gb(args))


def run_structured(backend: LLMBackend, prompts: list[str], validator, temperature: float,
                   max_new_tokens: int, tag: str, attempts: int = 3):
    """Call the model for every prompt and parse JSON; retry parse failures up to `attempts - 1` times
    (2 retries, nonce 1 and 2). Returns (results, raws, parse_stats)."""
    results: list = [None] * len(prompts)
    raws: list = [None] * len(prompts)
    pending = list(range(len(prompts)))
    fail_first = 0
    for att in range(attempts):
        if not pending:
            break
        texts = backend.generate_many([prompts[i] for i in pending], temperature, max_new_tokens,
                                      tag=tag, nonce=att)
        still = []
        for i, t in zip(pending, texts):
            raws[i] = t
            obj = validator(parse_json_obj(t))
            if obj is not None:
                results[i] = obj
            else:
                still.append(i)
        if att == 0:
            fail_first = len(still)
        pending = still
    pstats = dict(attempted=len(prompts), parse_fail_first=fail_first, parse_fail_final=len(pending))
    return results, raws, pstats


# ======================================================================================
# Stage: estimate (no LLM calls)
# ======================================================================================
def estimate_llm(args):
    ensure_dirs()
    sents, sel, docs = load_docs_sentences()
    sent_tok = load_sent_tokens(sents)
    used = defaultdict(set)
    ok, rej = make_round_candidates(sel, docs, sent_tok, 0, used)
    rej_reasons = Counter(c["outcome"] for c in rej)
    docs_with_ok = len({c["doc_id"] for c in ok})
    n_ok = len(ok)
    n_docs = len(sel["docs"])
    print(f"round 0: anchors drawn {n_ok + len(rej)} over {n_docs} docs; local-pass {n_ok}; "
          f"local-rejections {dict(rej_reasons)}; docs with >=1 eligible anchor: {docs_with_ok}")

    # proxy prompt token counts for round 0 (e5 tokenizer as a rough proxy)
    fact_batches = defaultdict(list)
    for c in ok:
        fact_batches[c["doc_id"]].append(c)
    fact_prompts = [prompt_fact([(c["origin"], docs[c["doc_id"]][c["origin"]][c["sent_idx"]])
                                 for c in cs]) for cs in fact_batches.values()]
    gen_prompts = [prompt_generate(docs[c["doc_id"]], c) for c in ok]
    adapt_prompts = [prompt_adapt(docs[c["doc_id"]], c, "PLACEHOLDER QUERY TEXT " * 8, "PLACEHOLDER") for c in ok]
    qph = "PLACEHOLDER QUERY TEXT " * 6
    verify_prompts = [prompt_verify_answer(docs[c["doc_id"]], c, lang, qph)
                      for c in ok for lang in ("ar", "en")]
    same_prompts = [prompt_same_answer(qph, "PLACEHOLDER ANSWER", "CANDIDATE ANSWER", "ar", lang)
                    for c in ok for lang in ("ar", "en")]
    presupp_prompts = [prompt_presupposition(docs[c["doc_id"]], c, lang, qph)
                       for c in ok for lang in ("ar", "en")]
    specific_prompts = [prompt_specificity(docs[c["doc_id"]], c, lang, qph)
                        for c in ok for lang in ("ar", "en")]
    fluency_prompts = [prompt_arabic_fluency(qph) for c in ok]
    backtrans_prompts = [prompt_backtranslate(qph, "ar", "en") for c in ok]
    faithful_prompts = [prompt_faithful("ar", "en", qph, qph, "PLACEHOLDER BACK-TRANSLATION " * 4) for c in ok]
    stage_prompts = dict(fact=fact_prompts, generate=gen_prompts, adapt=adapt_prompts, verify=verify_prompts,
                         same_answer=same_prompts, presupp=presupp_prompts, specific=specific_prompts,
                         fluency=fluency_prompts, backtrans=backtrans_prompts, faithful=faithful_prompts)
    all_prompts = [p for lst in stage_prompts.values() for p in lst]
    ptok = count_tokens_texts(all_prompts)
    i0 = 0
    stage_in, stage_out, stage_calls = {}, {}, {}
    for name, lst in stage_prompts.items():
        stage_in[name] = sum(ptok[i0:i0 + len(lst)])
        i0 += len(lst)
        stage_out[name] = len(lst) * EST_OUT_TOKENS[name]
        stage_calls[name] = len(lst)
    calls = sum(stage_calls.values())
    inp = sum(stage_in.values())
    out = sum(stage_out.values())
    hours = inp / EST_SPEED_PREFILL_TOK_S / 3600 + out / EST_SPEED_OUT_TOK_S / 3600
    per_cand_calls = 13  # generate 1 + adapt 1 + verify 2 + same_answer 2 + presupp 2 + specific 2 + fluency 1 + backtrans 1 + faithful 1
    per_cand_in = (inp - stage_in["fact"]) / max(1, n_ok)
    per_cand_out = (out - stage_out["fact"]) / max(1, n_ok)
    n_cand_r0 = max(1, int(round(n_ok * EST_FACT_BEARING_SHARE)))
    cal_s = EST_V1_MEASURED["seconds_per_call"]
    sc = {}
    for name, kr in (("keep_rate_25pct", 0.25), ("keep_rate_35pct", 0.35), ("keep_rate_45pct", 0.45)):
        kept_r0 = n_cand_r0 * kr
        rounds = (1 if kept_r0 >= TARGET_QUESTIONS else
                  min(ANCHOR_ROUNDS, 1 + math.ceil((TARGET_QUESTIONS - kept_r0) / max(kept_r0, 1e-9))))
        cand_total = n_cand_r0 * rounds
        calls_total = len(fact_prompts) * rounds + cand_total * per_cand_calls
        in_tot = n_cand_r0 * per_cand_in * rounds + stage_in["fact"] * rounds
        out_tot = n_cand_r0 * per_cand_out * rounds + stage_out["fact"] * rounds
        h_assumed = in_tot / EST_SPEED_PREFILL_TOK_S / 3600 + out_tot / EST_SPEED_OUT_TOK_S / 3600
        sc[name] = dict(assumed_keep_rate=kr, est_generated_candidates_round0=n_cand_r0,
                        expected_kept=min(TARGET_QUESTIONS, int(round(cand_total * kr))),
                        expected_kept_before_target_cap=int(round(cand_total * kr)),
                        rounds_needed_capped_at_max=rounds,
                        total_calls_upper_bound=int(calls_total),
                        input_tokens=int(in_tot), output_tokens=int(out_tot),
                        gpu_hours_at_assumed_rates=round(h_assumed, 2),
                        wall_hours_at_v1_per_call=round(calls_total * cal_s / 3600, 1),
                        wall_hours_at_1_5x_v1_per_call=round(calls_total * cal_s * 1.5 / 3600, 1),
                        wall_hours_at_2x_v1_per_call=round(calls_total * cal_s * 2.0 / 3600, 1))
    est = dict(
        prompt_version=PROMPT_VERSION,
        round0=dict(docs=n_docs, anchors=n_ok + len(rej), local_pass=n_ok, local_rejections=dict(rej_reasons),
                    docs_with_candidates=docs_with_ok, generated_candidates_est=n_cand_r0,
                    prompt_tokens_proxy={k: stage_in[k] for k in ("fact", "generate", "adapt", "verify")},
                    prompt_tokens_proxy_all=stage_in, output_tokens_est=stage_out, calls_by_stage=stage_calls,
                    note="round-0 upper bound: every candidate reaches every verification stage "
                         "(real calls are lower because rejected candidates stop early); no fact-bearing "
                         "failures assumed in call counts"),
        round0_calls=dict(stage_calls, total=calls),
        round0_tokens=dict(input=inp, output=out, total=inp + out),
        round0_gpu_hours_at_assumed_rates=round(hours, 2),
        assumptions=dict(prefill_tok_s=EST_SPEED_PREFILL_TOK_S, decode_tok_s=EST_SPEED_OUT_TOK_S,
                         out_tokens_per_call=EST_OUT_TOKENS, fact_bearing_share=EST_FACT_BEARING_SHARE,
                         per_candidate_calls_upper_bound=per_cand_calls,
                         v1_measured_throughput=EST_V1_MEASURED,
                         note="prompt tokens are an e5-tokenizer proxy; the LLM tokenizer differs by roughly "
                              "±25%. The calibrated wall-time columns multiply the estimated call count by the "
                              "v1 measured seconds/call (7B pair, 4-bit NF4, batch 4) and by 1.5x / 2x for the "
                              "slower 14B/Nemo 4-bit pair; run the 5-doc smoke test for a measured projection."),
        scenarios_to_reach_target=sc, target_questions=TARGET_QUESTIONS, max_rounds=ANCHOR_ROUNDS,
        min_docs_with_questions=MIN_DOCS_WITH_QUESTIONS, config=config_dict(),
    )
    (UNPC / "estimate.json").write_text(json.dumps(est, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== LLM estimate (v2; first round, upper-bound call counts) ===")
    print(f"anchors local-pass {n_ok}; local rejections {dict(rej_reasons)}")
    print("round-0 calls by stage: " + ", ".join(f"{k} {v}" for k, v in stage_calls.items()) + f" = {calls}")
    print(f"tokens (proxy): input {inp:,} | output {out:,} | total {inp + out:,}")
    print(f"GPU hours at assumed {EST_SPEED_OUT_TOK_S:.0f} dec tok/s, "
          f"{EST_SPEED_PREFILL_TOK_S:.0f} prefill tok/s: {hours:.2f} h")
    print(f"\ncalibration: v1 measured {EST_V1_MEASURED['calls']} calls in {EST_V1_MEASURED['seconds']} s = "
          f"{cal_s:.2f} s/call (7B pair, 4-bit NF4, batch 4); 14B/Nemo NF4 expected 1.5-2x slower per call")
    print(f"\nscenarios to reach {TARGET_QUESTIONS} kept questions over >= {MIN_DOCS_WITH_QUESTIONS} docs "
          f"(max {ANCHOR_ROUNDS} rounds; calls are an upper bound):")
    print(pd.DataFrame(sc).T.to_string())
    print("\nwrote", UNPC / "estimate.json")
    print("WAITING for user OK before any LLM calls (stage 'questions').")


# ======================================================================================
# Stage: questions
# ======================================================================================
class Lid:
    def __init__(self, path: Path):
        import fasttext
        self.model = fasttext.load_model(str(path))

    def predict(self, text: str) -> tuple[str, float]:
        t = str(text).replace("\n", " ").strip()
        if not t:
            return "", 0.0
        labels, probs = self.model.predict([t], k=1)   # list mode avoids the numpy-2 copy bug in fasttext-wheel
        lab = labels[0][0].replace("__label__", "")
        return lab, float(probs[0][0])


def check_hf_models(gen_model: str, verify_model: str) -> dict:
    """Ask the Hugging Face Hub about both models before loading anything.

    Prints gating / access status and STOPs (exit code 2) if either model is gated, private,
    disabled or has no safetensors weights. The HF token itself is never printed."""
    try:
        from huggingface_hub import HfApi, get_token
        api = HfApi()
    except Exception as e:
        print(f"ERROR: huggingface_hub is not usable: {e!r}")
        raise SystemExit(2)
    token = None
    try:
        token = get_token()
    except Exception:
        pass
    print(f"[model check] HF token present: {bool(token)} (value not printed)", flush=True)
    models = [("generator", gen_model)]
    if verify_model != gen_model:
        models.append(("verifier", verify_model))
    out, blocked = {}, []
    for role, m in models:
        try:
            info = api.model_info(m, files_metadata=False)
        except Exception as e:
            print(f"[model check] {role}: {m}: CANNOT QUERY THE HUB ({type(e).__name__}: {str(e)[:300]})")
            raise SystemExit(2)
        gated = getattr(info, "gated", None)
        private = bool(getattr(info, "private", False))
        disabled = bool(getattr(info, "disabled", False))
        st = getattr(info, "safetensors", None)
        params = getattr(st, "total", None) if st is not None else None
        card = getattr(info, "card_data", None)
        lic = getattr(card, "license", None) if card is not None else None
        files = [s.rfilename for s in (info.siblings or [])]
        has_weights = any(f.endswith(".safetensors") for f in files)
        has_tokenizer = "tokenizer_config.json" in files and (
            "tokenizer.json" in files or "tokenizer.model" in files)
        rec = dict(role=role, model=m, gated=gated, private=private, disabled=disabled,
                   license=str(lic) if lic is not None else None, params=params,
                   downloads=getattr(info, "downloads", None), n_files=len(files),
                   has_safetensors=has_weights, has_tokenizer=has_tokenizer, sha=info.sha)
        out[m] = rec
        pstr = f"{params / 1e9:.2f}B" if params else "n/a"
        print(f"[model check] {role}: {m} | gated={gated} private={private} disabled={disabled} "
              f"license={rec['license']} params={pstr} downloads={rec['downloads']} "
              f"files={len(files)} safetensors={has_weights} tokenizer={has_tokenizer}", flush=True)
        if gated or private or disabled or not has_weights or not has_tokenizer:
            blocked.append(rec)
    if blocked:
        for r in blocked:
            print(f"STOP: {r['role']} model {r['model']} is not freely downloadable: gated={r['gated']} "
                  f"private={r['private']} disabled={r['disabled']} safetensors={r['has_safetensors']} "
                  f"tokenizer={r['has_tokenizer']}. If it is gated, accept the licence on "
                  f"https://huggingface.co/{r['model']} with the account behind HF_TOKEN and rerun.")
        raise SystemExit(2)
    (UNPC / "model_check.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("[model check] all required models are public, ungated and downloadable: OK", flush=True)
    return out


def ensure_lid_model():
    if LID_MODEL.exists():
        return
    import requests
    LID_MODEL.parent.mkdir(parents=True, exist_ok=True)
    print(f"lid model missing; downloading {LID_URL} -> {LID_MODEL}", flush=True)
    with requests.get(LID_URL, stream=True, timeout=300) as r:
        r.raise_for_status()
        tmp = LID_MODEL.with_name(LID_MODEL.name + ".tmp")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(LID_MODEL)
    print(f"downloaded {LID_MODEL} ({LID_MODEL.stat().st_size / 1e6:.1f} MB)", flush=True)


def accept_policy(c: dict, accepted: list, doc_kept: Counter, args, target: int) -> str:
    total = len(accepted)
    n_ar = sum(1 for a in accepted if a["provenance"] == "generated_ar")
    n_en = total - n_ar
    docs_with = sum(1 for v in doc_kept.values() if v > 0)
    if doc_kept[c["doc_id"]] >= MAX_Q_PER_DOC:
        return "not_kept_doc_cap"
    if total < target:
        return "keep"
    if abs(n_ar - n_en) > PROVENANCE_TOL * total:
        minority = "generated_ar" if n_ar < n_en else "generated_en"
        return "keep" if c["provenance"] == minority else "not_kept_balance"
    if docs_with < MIN_DOCS_WITH_QUESTIONS and doc_kept[c["doc_id"]] == 0:
        return "keep"
    return "not_kept_target_reached"


def pre_skip(c: dict, accepted: list, doc_kept: Counter, args, target: int) -> str | None:
    if doc_kept[c["doc_id"]] >= MAX_Q_PER_DOC:
        return "not_kept_doc_cap"
    total = len(accepted)
    if total < target:
        return None
    n_ar = sum(1 for a in accepted if a["provenance"] == "generated_ar")
    n_en = total - n_ar
    docs_with = sum(1 for v in doc_kept.values() if v > 0)
    if abs(n_ar - n_en) > PROVENANCE_TOL * total:
        minority = "generated_ar" if n_ar < n_en else "generated_en"
        if c["provenance"] != minority:
            return "not_kept_balance"
        return None
    if docs_with < MIN_DOCS_WITH_QUESTIONS:
        return None if doc_kept[c["doc_id"]] == 0 else "not_kept_target_reached"
    return "not_kept_target_reached"


STAGE_TAGS = ("fact", "generate", "adapt", "verify", "same_answer", "presupp", "specific",
              "fluency", "backtrans", "faithful")
PARSE_STATS_KEYS = ("fact", "generate", "adapt", "verify_ar", "verify_en", "same_answer_ar", "same_answer_en",
                    "presupp_ar", "presupp_en", "specific_ar", "specific_en", "fluency", "backtrans", "faithful")


def _stage_snapshot() -> dict:
    out = {}
    for tag in STAGE_TAGS:
        st = STAGE_STATS.get(tag) or dict(model=None, calls=0, prompt_tokens=0, completion_tokens=0, seconds=0.0)
        out[tag] = dict(model=st["model"], calls=st["calls"], prompt_tokens=st["prompt_tokens"],
                        completion_tokens=st["completion_tokens"], seconds=round(st["seconds"], 2),
                        seconds_per_call=round(st["seconds"] / st["calls"], 3) if st["calls"] else None,
                        calls_per_s=round(st["calls"] / st["seconds"], 3) if st["seconds"] > 0 else None,
                        output_tok_per_s=round(st["completion_tokens"] / st["seconds"], 1) if st["seconds"] > 0 else None,
                        prompt_tok_per_s=round(st["prompt_tokens"] / st["seconds"], 1) if st["seconds"] > 0 else None)
    for tag, st in STAGE_STATS.items():
        if tag not in out:
            out[tag] = dict(model=st["model"], calls=st["calls"], prompt_tokens=st["prompt_tokens"],
                            completion_tokens=st["completion_tokens"], seconds=round(st["seconds"], 2),
                            seconds_per_call=round(st["seconds"] / st["calls"], 3) if st["calls"] else None,
                            calls_per_s=round(st["calls"] / st["seconds"], 3) if st["seconds"] > 0 else None,
                            output_tok_per_s=round(st["completion_tokens"] / st["seconds"], 1) if st["seconds"] > 0 else None,
                            prompt_tok_per_s=round(st["prompt_tokens"] / st["seconds"], 1) if st["seconds"] > 0 else None)
    return out


def build_smoke_summary(args, out_dir: Path, t_start: float, rounds_run: int, n_kept: int,
                        n_gen_candidates: int, n_checkable: int, parse_stats: dict, phase_wall: dict) -> dict:
    stats = _stage_snapshot()
    est_path = UNPC / "estimate.json"
    est = json.loads(est_path.read_text(encoding="utf-8")) if est_path.exists() else None
    keep_rate = (n_kept / n_gen_candidates) if n_gen_candidates else None
    gen_model = args.gen_model
    ver_model = args.verify_model or args.gen_model
    load_sum = sum(LOAD_STATS.get(m, 0.0) for m in ({gen_model, ver_model}))
    proj = None
    measured_tags = [t for t in STAGE_TAGS if stats.get(t, {}).get("seconds_per_call")]
    if est and measured_tags and keep_rate is not None:
        ec = est["round0_calls"]
        per_call = {t: stats[t]["seconds_per_call"] for t in measured_tags}
        r0 = {t: ec.get(t, 0) * per_call[t] for t in measured_tags}
        r0_total = sum(r0.values())
        n_cand_est = int(est["round0"].get("generated_candidates_est") or est["round0"]["local_pass"])
        target = args.target
        max_rounds = int(args.max_rounds)
        total_round0 = r0_total + load_sum
        scen = {}
        for name, kr in (("measured_keep_rate", keep_rate), ("keep_rate_25pct", 0.25),
                         ("keep_rate_35pct", 0.35), ("keep_rate_45pct", 0.45)):
            exp_kept = kr * n_cand_est
            extra = 0 if exp_kept >= target else math.ceil((target - exp_kept) / max(exp_kept, 1e-9))
            rounds_used = min(1 + int(extra), max_rounds)
            scen[name] = dict(assumed_keep_rate=round(kr, 4), expected_kept_round0=int(round(exp_kept)),
                              extra_rounds_needed=int(extra), rounds_used_capped=rounds_used,
                              expected_kept_capped=int(round(exp_kept * rounds_used)),
                              projected_total_hours=round(total_round0 * rounds_used / 3600, 2))
        proj = dict(
            basis="measured seconds/call per stage x round-0 call counts in estimate.json (upper bound: every "
                  "candidate reaches every stage); each extra round assumed to cost the same as round 0 "
                  "(incl. model loads); rounds capped at --max-rounds",
            est_round0_calls=ec, measured_seconds_per_call=per_call,
            stages_without_measurement=[t for t in STAGE_TAGS if t not in measured_tags],
            round0_hours_by_stage={t: round(v / 3600, 2) for t, v in r0.items()},
            round0_hours=round(r0_total / 3600, 2), round0_hours_incl_model_loads=round(total_round0 / 3600, 2),
            keep_rate_measured=round(keep_rate, 4),
            projected_total_hours_measured_keep_rate=scen["measured_keep_rate"]["projected_total_hours"],
            extra_rounds_measured_keep_rate=scen["measured_keep_rate"]["extra_rounds_needed"],
            scenarios=scen,
        )
    summary = dict(
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"), limit_docs=int(args.limit_docs),
        dtype=args.dtype, load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
        rounds_run=rounds_run, n_kept=n_kept, n_generate_candidates=n_gen_candidates,
        n_passed_local_checks=n_checkable,
        keep_rate_of_generated_candidates=round(keep_rate, 4) if keep_rate is not None else None,
        wall_seconds_total=round(time.time() - t_start, 1),
        phase_wall_seconds={k: round(v, 2) for k, v in phase_wall.items()},
        gpu=dict(GPU_INFO), model_load_seconds=dict(LOAD_STATS), stage_stats=stats,
        parse_stats=parse_stats, projected_full_run=proj,
        note="tokens and seconds are measured on NEW LLM calls only; cache hits are not timed. "
             "Smoke outputs are written to data/unpc/smoke/ and reused (via llm_cache/) by the full run.",
    )
    (out_dir / "smoke_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== SMOKE SUMMARY (limit-docs=%s, rounds=%s) ===" % (args.limit_docs, rounds_run), flush=True)
    if getattr(args, "load_in_4bit", False):
        print("mode: 4-bit NF4 (bitsandbytes)", flush=True)
    g = GPU_INFO
    print(f"GPU: {g.get('name')} total {g.get('total_gb')} GB; peak per model: {g.get('by_model')}", flush=True)
    print(f"model load seconds: {dict(LOAD_STATS)}", flush=True)
    print("| tag | model | calls | prompt tok | completion tok | wall s | s/call | out tok/s |", flush=True)
    for tag, d in stats.items():
        print(f"| {tag} | {d['model']} | {d['calls']} | {d['prompt_tokens']} | {d['completion_tokens']} | "
              f"{d['seconds']} | {d['seconds_per_call']} | {d['output_tok_per_s']} |", flush=True)
    print("time per stage (wall s): " + ", ".join(f"{k} {v:.1f}" for k, v in phase_wall.items()), flush=True)
    print(f"kept {n_kept} over {rounds_run} round(s); generate candidates {n_gen_candidates}; "
          f"keep rate {summary['keep_rate_of_generated_candidates']}", flush=True)
    if proj:
        print(f"PROJECTED full run: round 0 = {proj['round0_hours_incl_model_loads']} h incl. model loads "
              f"(by stage {proj['round0_hours_by_stage']}); with measured keep rate -> "
              f"{proj['extra_rounds_measured_keep_rate']} extra round(s) -> "
              f"{proj['projected_total_hours_measured_keep_rate']} h total", flush=True)
        for name, s in proj["scenarios"].items():
            print(f"  scenario {name}: keep_rate={s['assumed_keep_rate']} extra_rounds={s['extra_rounds_needed']} "
                  f"rounds={s['rounds_used_capped']} expected_kept={s['expected_kept_capped']} "
                  f"-> {s['projected_total_hours']} h", flush=True)
        if proj["stages_without_measurement"]:
            print(f"  WARNING: no smoke calls measured for {proj['stages_without_measurement']}; "
                  f"projection excludes them", flush=True)
    print(f"wrote {out_dir / 'smoke_summary.json'}", flush=True)
    return summary


def preserve_v1_artifacts(out_dir: Path):
    """v2: rename the previous qa.parquet (v1) to qa_v1.parquet and keep v1 side files."""
    qa_path = out_dir / "qa.parquet"
    if qa_path.exists():
        try:
            old_ver = str(pd.read_parquet(qa_path, columns=["prompt_version"])["prompt_version"].iloc[0])
        except Exception:
            old_ver = ""
        if old_ver != PROMPT_VERSION:
            bak = out_dir / "qa_v1.parquet"
            if not bak.exists():
                qa_path.replace(bak)
                print(f"preserved previous qa.parquet (prompt_version={old_ver!r}) as {bak.name}", flush=True)
            else:
                print(f"WARNING: {bak.name} already exists; previous qa.parquet (prompt_version={old_ver!r}) "
                      f"will be replaced by {PROMPT_VERSION}", flush=True)
    for src_name, dst_name in (("qa_log.jsonl", "qa_v1_log.jsonl"),
                               ("questions_run.json", "questions_run_v1.json"),
                               ("build_report.md", "build_report_v1.md"),
                               ("questions_per_doc.csv", "questions_per_doc_v1.csv"),
                               ("README_unpc.md", "README_unpc_v1.md")):
        src, dst = out_dir / src_name, out_dir / dst_name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)


def check_required_models(gen_model_name: str, verify_model_name: str):
    """v2 model policy: 14B generator + Nemo verifier only; never fall back to 7B models."""
    for role, mid in (("generator", gen_model_name), ("verifier", verify_model_name)):
        if mid.lower() in FORBIDDEN_7B_MODELS or re.search(r"(?<!\d)7b(?!\w)", mid.lower()):
            raise SystemExit(
                f"STOP: {role} model '{mid}' is 7B-class; prompt_version {PROMPT_VERSION} requires "
                f"--gen-model {REQUIRED_GEN_MODEL} and --verify-model {REQUIRED_VERIFY_MODEL}. "
                f"Do not fall back to 7B models.")
    if gen_model_name != REQUIRED_GEN_MODEL or verify_model_name != REQUIRED_VERIFY_MODEL:
        raise SystemExit(
            f"STOP: prompt_version {PROMPT_VERSION} requires --gen-model {REQUIRED_GEN_MODEL} and "
            f"--verify-model {REQUIRED_VERIFY_MODEL}; got generator '{gen_model_name}', "
            f"verifier '{verify_model_name}'.")


def run_questions(args):
    ensure_dirs()
    t_start = time.time()
    smoke = int(args.limit_docs or 0) > 0
    out_dir = (UNPC / "smoke") if smoke else UNPC
    out_dir.mkdir(parents=True, exist_ok=True)
    if not smoke:
        preserve_v1_artifacts(out_dir)
    stats_reset_progress()
    sents, sel, docs = load_docs_sentences()
    if smoke:
        sel = dict(sel)
        sel["docs"] = sorted(sel["docs"], key=lambda d: int(d["doc_seq"]))[: int(args.limit_docs)]
        print(f"SMOKE MODE: limiting to the first {len(sel['docs'])} documents "
              f"(doc_seq {sel['docs'][0]['doc_seq']}..{sel['docs'][-1]['doc_seq']}); targets are "
              f"unlimited (doc cap {MAX_Q_PER_DOC} still applies); outputs -> {out_dir}", flush=True)
    sent_tok = load_sent_tokens(sents)
    evindex = EvidenceIndex(docs)
    ensure_lid_model()
    lid = Lid(LID_MODEL)

    gen_model_name = "stub" if args.backend == "stub" else args.gen_model
    verify_model_name = "stub" if args.backend == "stub" else (args.verify_model or args.gen_model)
    if args.backend != "stub":
        check_required_models(gen_model_name, verify_model_name)
    if args.backend == "hf":
        check_hf_models(gen_model_name, verify_model_name)
    if getattr(args, "load_in_4bit", False):
        print(f"4-BIT MODE: linear layers quantised to NF4 (bitsandbytes); generator {gen_model_name}, "
              f"verifier {verify_model_name} (~9-12 GB VRAM per resident model)", flush=True)
    print(f"models: generator={gen_model_name}, verifier={verify_model_name}, backend={args.backend}, "
          f"prompt_version={PROMPT_VERSION}", flush=True)

    backend = make_backend(args)
    verify_backend = backend if verify_model_name == gen_model_name else make_backend_verify(args, verify_model_name)

    target = 10 ** 9 if smoke else args.target
    phase_wall: dict = defaultdict(float)
    parse_stats: dict = {k: dict(attempted=0, parse_fail_first=0, parse_fail_final=0) for k in PARSE_STATS_KEYS}

    def merge_parse(key: str, ps: dict):
        cur = parse_stats.setdefault(key, dict(attempted=0, parse_fail_first=0, parse_fail_final=0))
        for k in cur:
            cur[k] += int(ps.get(k, 0))

    accepted: list[dict] = []
    doc_kept: Counter = Counter()
    used_anchors: dict = defaultdict(set)
    log_rows: list[dict] = []
    stop = False
    rounds_run = 0
    n_gen_candidates = 0
    n_checkable = 0

    for r in range(args.max_rounds):
        if stop:
            break
        rounds_run = r + 1
        print(f"--- round {r} ---", flush=True)
        ok, rej = make_round_candidates(sel, docs, sent_tok, r, used_anchors)
        for c in rej:
            log_rows.append(c)
        by_doc: dict = defaultdict(list)
        for c in ok:
            by_doc[c["doc_id"]].append(c)

        # ---- phase 1: fact-bearing judgement (one call per doc, JSON, up to 2 retries) ----
        t_ph = time.time()
        fact_docs = sorted(by_doc, key=lambda d: by_doc[d][0]["doc_seq"])
        fres: list = []
        fact_att = fact_fail_first = fact_fail_final = 0
        if fact_docs:
            fact_prompts = [prompt_fact([(c["origin"], docs[c["doc_id"]][c["origin"]][c["sent_idx"]])
                                         for c in by_doc[did]]) for did in fact_docs]
            raw_fact = backend.generate_many(fact_prompts, 0.0, args.max_fact_tokens, tag="fact")
            fact_att = len(fact_docs)
            fres = [None] * len(fact_docs)
            need_retry = []
            for k, did in enumerate(fact_docs):
                v = valid_fact(parse_json_obj(raw_fact[k]), len(by_doc[did]))
                fres[k] = v
                if v is None:
                    need_retry.append(k)
            fact_fail_first = len(need_retry)
            for nonce in (1, 2):
                if not need_retry:
                    break
                retry_prompts = [prompt_fact([(c["origin"], docs[c["doc_id"]][c["origin"]][c["sent_idx"]])
                                              for c in by_doc[fact_docs[k]]]) for k in need_retry]
                raw2 = backend.generate_many(retry_prompts, 0.0, args.max_fact_tokens, tag="fact", nonce=nonce)
                still = []
                for k, raw_k in zip(need_retry, raw2):
                    did = fact_docs[k]
                    v = valid_fact(parse_json_obj(raw_k), len(by_doc[did]))
                    if v is not None:
                        fres[k] = v
                    else:
                        still.append(k)
                need_retry = still
            fact_fail_final = len(need_retry)
        merge_parse("fact", dict(attempted=fact_att, parse_fail_first=fact_fail_first,
                                 parse_fail_final=fact_fail_final))
        phase_wall["fact"] += time.time() - t_ph

        eligible = []
        for did, v in zip(fact_docs, fres):
            cs = by_doc[did]
            if v is None:
                for c in cs:
                    c["outcome"] = "rejected_fact_parse"
                    log_rows.append(c)
                continue
            fbset = set(v["fact_bearing"])
            for k, c in enumerate(cs, 1):
                if k in fbset:
                    eligible.append(c)
                else:
                    c["outcome"] = "rejected_not_fact_bearing"
                    log_rows.append(c)

        # ---- generation phase (origin language) ----
        to_gen, skipped = [], []
        for c in eligible:
            why = pre_skip(c, accepted, doc_kept, args, target)
            if why:
                c["outcome"] = why
                skipped.append(c)
                log_rows.append(c)
            else:
                to_gen.append(c)
        n_gen_candidates += len(to_gen)
        gen_prompts = [prompt_generate(docs[c["doc_id"]], c) for c in to_gen]
        t_ph = time.time()
        gen_res, _, gen_ps = run_structured(backend, gen_prompts, valid_gen, temperature=args.temperature_gen,
                                            max_new_tokens=args.max_gen_tokens, tag="generate")
        phase_wall["generate"] += time.time() - t_ph
        merge_parse("generate", gen_ps)
        gen_ok = []
        for c, g in zip(to_gen, gen_res):
            if g is None:
                c["outcome"] = "rejected_gen_parse"
                log_rows.append(c)
                continue
            c["origin_query"] = g["query"]
            c["answer"] = g["answer"]
            gen_ok.append(c)

        # ---- adaptation phase (other language) ----
        adapt_prompts = [prompt_adapt(docs[c["doc_id"]], c, c["origin_query"], c["answer"]) for c in gen_ok]
        t_ph = time.time()
        adapt_res, _, adapt_ps = run_structured(backend, adapt_prompts, valid_adapt,
                                                temperature=args.temperature_gen,
                                                max_new_tokens=args.max_gen_tokens, tag="adapt")
        phase_wall["adapt"] += time.time() - t_ph
        merge_parse("adapt", adapt_ps)
        adapt_ok = []
        for c, a in zip(gen_ok, adapt_res):
            if a is None:
                c["outcome"] = "rejected_adapt_parse"
                log_rows.append(c)
                continue
            q_origin, q_other = c["origin_query"], a["query"]
            c["question_ar"] = q_origin if c["origin"] == "ar" else q_other
            c["question_en"] = q_origin if c["origin"] == "en" else q_other
            adapt_ok.append(c)

        # ---- v2 local deterministic checks: word count, ar/en ratio, script purity, deictic, LID, overlap, unique evidence ----
        t_ph = time.time()
        checkable = []
        for c in adapt_ok:
            reason = None
            did = c["doc_id"]
            q_ar, q_en = c["question_ar"], c["question_en"]
            wc_ar, wc_en = len(q_ar.split()), len(q_en.split())
            c["word_count_ar"], c["word_count_en"] = wc_ar, wc_en
            for lang, wc in (("ar", wc_ar), ("en", wc_en)):
                if not (WORD_COUNT_LO <= wc <= WORD_COUNT_HI):
                    reason = f"rejected_word_count_{lang}"
                    break
            if reason is None:
                ratio = wc_ar / max(1, wc_en)
                c["word_count_ratio"] = round(ratio, 4)
                if not (WORD_RATIO_LO <= ratio <= WORD_RATIO_HI):
                    reason = "rejected_word_count_ratio"
            if reason is None:
                for lang in ("ar", "en"):
                    if not script_purity_ok(c["question_" + lang], lang):
                        reason = f"rejected_script_purity_{lang}"
                        break
            if reason is None:
                for lang in ("ar", "en"):
                    if is_deictic(c["question_" + lang], lang):
                        reason = f"rejected_deictic_{lang}"
                        break
            if reason is None:
                for lang in ("ar", "en"):
                    lab, prob = lid.predict(c["question_" + lang])
                    c[f"lid_prob_{lang}"] = round(float(prob), 4)
                    c[f"lid_lab_{lang}"] = lab
                    if lab != lang or prob < LID_MIN:
                        reason = f"rejected_language_id_{lang}"
                        break
            if reason is None:
                for lang in ("ar", "en"):
                    ev = docs[did][lang][c["sent_idx"]]
                    ov = overlap_jaccard(c["question_" + lang], ev, lang)
                    c["overlap_" + lang] = round(ov, 4)
                    if ov > OVERLAP_MAX:
                        reason = f"rejected_lexical_overlap_{lang}"
                        break
            if reason is None:
                other_a = evindex.appears_elsewhere(did, "ar", docs[did]["ar"][c["sent_idx"]])
                other_e = evindex.appears_elsewhere(did, "en", docs[did]["en"][c["sent_idx"]])
                if other_a or other_e:
                    c["shared_with"] = other_a or other_e
                    reason = "rejected_evidence_shared"
            if reason:
                c["outcome"] = reason
                log_rows.append(c)
            else:
                checkable.append(c)
        phase_wall["local_checks"] += time.time() - t_ph
        n_checkable += len(checkable)

        # ---- v2 verification (a): blind independent answer + anchor index + answer agreement, per language ----
        cur = checkable
        for lang in ("ar", "en"):
            if not cur:
                break
            t_ph = time.time()
            v_prompts = [prompt_verify_answer(docs[c["doc_id"]], c, lang, c["question_" + lang]) for c in cur]
            v_res, _, v_ps = run_structured(verify_backend, v_prompts, valid_verify_answer, temperature=0.0,
                                            max_new_tokens=args.max_verify_tokens, tag="verify")
            phase_wall[f"verify_{lang}"] += time.time() - t_ph
            merge_parse(f"verify_{lang}", v_ps)
            stage_ok, judge = [], []
            for c, v in zip(cur, v_res):
                did = c["doc_id"]
                _, k_anchor = fmt_window(docs[did], c["sent_idx"], lang)
                if v is None:
                    c["outcome"] = f"rejected_verify_parse_{lang}"
                    log_rows.append(c)
                    continue
                c["verify_answer_" + lang] = v["answer"] or ""
                if v["index"] is None:
                    c["outcome"] = f"rejected_not_answerable_{lang}"
                    log_rows.append(c)
                    continue
                c[f"verify_index_{lang}"] = int(v["index"])
                if int(v["index"]) != k_anchor:
                    c["outcome"] = f"rejected_wrong_index_{lang}"
                    log_rows.append(c)
                    continue
                if lang == c["origin"]:
                    f1 = answer_token_f1(c["verify_answer_" + lang], c["answer"], lang)
                    c["answer_f1_" + lang] = round(float(f1), 4)
                    if f1 >= ANSWER_F1_MIN:
                        c[f"answer_match_{lang}"] = "f1"
                        c["answerable_" + lang] = True
                        stage_ok.append(c)
                        continue
                judge.append(c)
            if judge:
                t_ph = time.time()
                j_prompts = [prompt_same_answer(c["question_ar"] if c["origin"] == "ar" else c["question_en"],
                                                c["answer"], c["verify_answer_" + lang],
                                                c["origin"], lang) for c in judge]
                j_res, _, j_ps = run_structured(verify_backend, j_prompts, valid_yes_no, temperature=0.0,
                                                max_new_tokens=args.max_yesno_tokens, tag="same_answer")
                phase_wall["same_answer_" + lang] += time.time() - t_ph
                merge_parse(f"same_answer_{lang}", j_ps)
                for c, j in zip(judge, j_res):
                    if j is None:
                        c["outcome"] = f"rejected_same_answer_parse_{lang}"
                        log_rows.append(c)
                    elif not j["yes"]:
                        c["outcome"] = f"rejected_answer_mismatch_{lang}"
                        log_rows.append(c)
                    else:
                        c[f"answer_match_{lang}"] = "llm"
                        c["answerable_" + lang] = True
                        stage_ok.append(c)
            cur = stage_ok

        # ---- v2 verification (b): presupposition (question assumes facts not stated in the passage?), per language ----
        for lang in ("ar", "en"):
            if not cur:
                break
            t_ph = time.time()
            p_prompts = [prompt_presupposition(docs[c["doc_id"]], c, lang, c["question_" + lang]) for c in cur]
            p_res, _, p_ps = run_structured(verify_backend, p_prompts, valid_yes_no, temperature=0.0,
                                            max_new_tokens=args.max_yesno_tokens, tag="presupp")
            phase_wall[f"presupposition_{lang}"] += time.time() - t_ph
            merge_parse(f"presupp_{lang}", p_ps)
            nxt = []
            for c, v in zip(cur, p_res):
                if v is None:
                    c["outcome"] = f"rejected_presupposition_parse_{lang}"
                    log_rows.append(c)
                elif v["yes"]:
                    c["outcome"] = f"rejected_presupposition_{lang}"
                    log_rows.append(c)
                else:
                    nxt.append(c)
            cur = nxt

        # ---- v2 verification (c): specificity (would it identify this passage among thousands of UN docs?), per language ----
        for lang in ("ar", "en"):
            if not cur:
                break
            t_ph = time.time()
            s_prompts = [prompt_specificity(docs[c["doc_id"]], c, lang, c["question_" + lang]) for c in cur]
            s_res, _, s_ps = run_structured(verify_backend, s_prompts, valid_yes_no, temperature=0.0,
                                            max_new_tokens=args.max_yesno_tokens, tag="specific")
            phase_wall[f"specificity_{lang}"] += time.time() - t_ph
            merge_parse(f"specific_{lang}", s_ps)
            nxt = []
            for c, v in zip(cur, s_res):
                if v is None:
                    c["outcome"] = f"rejected_specificity_parse_{lang}"
                    log_rows.append(c)
                elif not v["yes"]:
                    c["outcome"] = f"rejected_insufficient_specificity_{lang}"
                    log_rows.append(c)
                else:
                    nxt.append(c)
            cur = nxt

        # ---- v2 verification (d): Arabic fluency ----
        if cur:
            t_ph = time.time()
            fl_prompts = [prompt_arabic_fluency(c["question_ar"]) for c in cur]
            fl_res, _, fl_ps = run_structured(verify_backend, fl_prompts, valid_yes_no, temperature=0.0,
                                              max_new_tokens=args.max_yesno_tokens, tag="fluency")
            phase_wall["fluency"] += time.time() - t_ph
            merge_parse("fluency", fl_ps)
            nxt = []
            for c, v in zip(cur, fl_res):
                if v is None:
                    c["outcome"] = "rejected_fluency_parse"
                    log_rows.append(c)
                elif not v["yes"]:
                    c["outcome"] = "rejected_arabic_fluency"
                    log_rows.append(c)
                else:
                    nxt.append(c)
            cur = nxt

        # ---- v2 verification (e): adaptation faithfulness (back-translate adapted -> origin, then judge) ----
        if cur:
            t_ph = time.time()
            bt_prompts = []
            for c in cur:
                tlang = "en" if c["origin"] == "ar" else "ar"
                bt_prompts.append(prompt_backtranslate(c["question_" + tlang], tlang, c["origin"]))
            bt_res, _, bt_ps = run_structured(verify_backend, bt_prompts, valid_translation, temperature=0.0,
                                              max_new_tokens=args.max_verify_tokens, tag="backtrans")
            phase_wall["backtranslation"] += time.time() - t_ph
            merge_parse("backtrans", bt_ps)
            bt_ok = []
            for c, bt in zip(cur, bt_res):
                if bt is None:
                    c["outcome"] = "rejected_backtrans_parse"
                    log_rows.append(c)
                    continue
                c["back_translation"] = bt["translation"]
                bt_ok.append(c)
            if bt_ok:
                t_ph = time.time()
                f_prompts = []
                for c in bt_ok:
                    tlang = "en" if c["origin"] == "ar" else "ar"
                    q_origin = c["question_ar"] if c["origin"] == "ar" else c["question_en"]
                    q_adapt = c["question_" + tlang]
                    f_prompts.append(prompt_faithful(c["origin"], tlang, q_origin, q_adapt, c["back_translation"]))
                f_res, _, f_ps = run_structured(verify_backend, f_prompts, valid_yes_no, temperature=0.0,
                                                max_new_tokens=args.max_yesno_tokens, tag="faithful")
                phase_wall["faithful"] += time.time() - t_ph
                merge_parse("faithful", f_ps)
                nxt = []
                for c, v in zip(bt_ok, f_res):
                    if v is None:
                        c["outcome"] = "rejected_faithful_parse"
                        log_rows.append(c)
                    elif not v["yes"]:
                        c["outcome"] = "rejected_unfaithful_adapt"
                        log_rows.append(c)
                    else:
                        c["faithful_adapt"] = True
                        nxt.append(c)
                cur = nxt
            else:
                cur = []

        # ---- final acceptance ----
        t_ph = time.time()
        for c in cur:
            decision = accept_policy(c, accepted, doc_kept, args, target)
            c["outcome"] = "kept" if decision == "keep" else decision
            log_rows.append(c)
            if decision == "keep":
                accepted.append(c)
                doc_kept[c["doc_id"]] += 1
        phase_wall["acceptance"] += time.time() - t_ph

        total = len(accepted)
        n_ar = sum(1 for a in accepted if a["provenance"] == "generated_ar")
        n_en = total - n_ar
        docs_with = sum(1 for v in doc_kept.values() if v > 0)
        balanced = total > 0 and abs(n_ar - n_en) <= PROVENANCE_TOL * total
        print(f"round {r}: kept so far {total} (generated_ar {n_ar}, generated_en {n_en}), "
              f"docs with >=1 kept {docs_with}, balanced={balanced}", flush=True)
        if total >= args.target and balanced and docs_with >= MIN_DOCS_WITH_QUESTIONS:
            stop = True

    # ---------- write qa.parquet ----------
    t_ph = time.time()
    accepted.sort(key=lambda c: (c["doc_seq"], c["sent_idx"]))
    rows = []
    for c in accepted:
        did = c["doc_id"]
        sidx = c["sent_idx"]
        q_ar, q_en = c["question_ar"], c["question_en"]
        q_origin = q_ar if c["origin"] == "ar" else q_en
        rows.append(dict(
            qa_id=c["qa_id"], corpus="unpc", answer=c["answer"], question=q_origin,
            question_lang=c["origin"], gold_doc_id=did, gold_lang=c["origin"], gold_article="",
            top1_score=np.nan, top2_score=np.nan, margin=np.nan, keep=True,
            question_ar=q_ar, question_en=q_en, split=dev_test_split(did),
            evidence_line_id=f"{did}:L{sidx:05d}",
            evidence_text_ar=docs[did]["ar"][sidx], evidence_text_en=docs[did]["en"][sidx],
            evidence_sent_idx_ar=sidx, evidence_sent_idx_en=sidx,
            query_style=c["style"], question_provenance=c["provenance"],
            gen_model=gen_model_name, verify_model=verify_model_name, prompt_version=PROMPT_VERSION,
            answerable_ar=bool(c.get("answerable_ar")), answerable_en=bool(c.get("answerable_en")),
            overlap_ar=float(c.get("overlap_ar", np.nan)), overlap_en=float(c.get("overlap_en", np.nan)),
            verify_answer_ar=str(c.get("verify_answer_ar", "")),
            verify_answer_en=str(c.get("verify_answer_en", "")),
            faithful_adapt=bool(c.get("faithful_adapt", False)),
        ))
    qa = pd.DataFrame(rows, columns=QA_COLUMNS)
    qa["top1_score"] = qa["top1_score"].astype("float64")
    qa["top2_score"] = qa["top2_score"].astype("float64")
    qa["margin"] = qa["margin"].astype("float64")
    qa["keep"] = qa["keep"].astype(bool)
    qa["evidence_sent_idx_ar"] = qa["evidence_sent_idx_ar"].astype("int64")
    qa["evidence_sent_idx_en"] = qa["evidence_sent_idx_en"].astype("int64")
    qa["answerable_ar"] = qa["answerable_ar"].astype(bool)
    qa["answerable_en"] = qa["answerable_en"].astype(bool)
    qa["overlap_ar"] = qa["overlap_ar"].astype("float64")
    qa["overlap_en"] = qa["overlap_en"].astype("float64")
    qa["verify_answer_ar"] = qa["verify_answer_ar"].astype(str)
    qa["verify_answer_en"] = qa["verify_answer_en"].astype(str)
    qa["faithful_adapt"] = qa["faithful_adapt"].astype(bool)
    write_parquet(qa, out_dir / "qa.parquet")
    with open(out_dir / "qa_log.jsonl", "w", encoding="utf-8") as f:
        for c in log_rows:
            f.write(json.dumps(c, ensure_ascii=False, default=str) + "\n")

    outcomes = Counter(c["outcome"] for c in log_rows)
    bsc = list(getattr(backend, "batch_size_changes", []))
    if verify_backend is not backend:
        bsc += list(getattr(verify_backend, "batch_size_changes", []))
    final_total = len(accepted)
    final_n_ar = sum(1 for a in accepted if a["provenance"] == "generated_ar")
    final_balanced = final_total > 0 and abs(final_n_ar - (final_total - final_n_ar)) <= PROVENANCE_TOL * final_total
    final_docs = len({a["doc_id"] for a in accepted})
    target_met = bool(final_total >= args.target and final_balanced and final_docs >= MIN_DOCS_WITH_QUESTIONS)
    stop_reason = ("smoke_test" if smoke else
                   "target_met" if target_met else
                   "max_rounds_reached" if rounds_run >= args.max_rounds else "stopped")
    run_info = dict(
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        runtime_seconds=round(time.time() - t_start, 1),
        backend=args.backend, gen_model=gen_model_name, verify_model=verify_model_name,
        dtype=args.dtype, load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
        prompt_version=PROMPT_VERSION, temperature_gen=args.temperature_gen,
        target=args.target, max_rounds=args.max_rounds, rounds_run=rounds_run,
        limit_docs=int(args.limit_docs or 0), smoke=smoke,
        stop_reason=stop_reason, target_met=False if smoke else target_met,
        n_kept=len(accepted), outcomes=dict(outcomes),
        per_provenance=dict(Counter(a["provenance"] for a in accepted)),
        per_style=dict(Counter(a["style"] for a in accepted)),
        per_split=dict(Counter(dev_test_split(a["doc_id"]) for a in accepted)),
        docs_with_questions=len({a["doc_id"] for a in accepted}),
        parse_stats=parse_stats,
        batch_size_initial=int(args.batch_size), batch_size_final=getattr(backend, "batch_size", None),
        batch_size_changes=bsc,
        total_calls_logged=sum(1 for _ in _read_jsonl(UNPC / "llm_usage.jsonl")) if (UNPC / "llm_usage.jsonl").exists() else 0,
        usage_totals=_usage_totals(),
    )
    (out_dir / "questions_run.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out_dir / 'qa.parquet'} ({len(qa)} rows); outcomes: {dict(outcomes)}")
    print(json.dumps(run_info["usage_totals"], indent=1))
    phase_wall["write"] += time.time() - t_ph
    if smoke:
        build_smoke_summary(args, out_dir, t_start, rounds_run, len(accepted), n_gen_candidates,
                            n_checkable, parse_stats, phase_wall)


def make_backend_verify(args, verify_model: str):
    if args.backend == "api":
        base = args.api_base or os.environ.get("UNPC_API_BASE", "https://api.openai.com/v1")
        return ApiBackend(verify_model, base, args.api_key_env, workers=args.workers)
    return HFBackend(verify_model, dtype=args.dtype, batch_size=args.batch_size,
                     load_in_4bit=bool(getattr(args, "load_in_4bit", False)),
                     min_free_gb=gpu_min_free_gb(args))


def _read_jsonl(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _usage_totals() -> dict:
    calls = 0
    pt = ct = 0
    by_tag: dict = defaultdict(lambda: dict(calls=0, prompt_tokens=0, completion_tokens=0))
    secs = 0.0
    if (UNPC / "llm_usage.jsonl").exists():
        for r in _read_jsonl(UNPC / "llm_usage.jsonl"):
            u = r.get("usage") or {}
            calls += 1
            p = int(u.get("prompt_tokens") or 0)
            c = int(u.get("completion_tokens") or 0)
            pt += p
            ct += c
            secs += float(r.get("seconds") or 0.0)
            t = by_tag[r.get("tag", "?")]
            t["calls"] += 1
            t["prompt_tokens"] += p
            t["completion_tokens"] += c
    return dict(calls=calls, prompt_tokens=pt, completion_tokens=ct, total_tokens=pt + ct,
                seconds=round(secs, 1), by_tag=dict(by_tag))


QA_COLUMNS = [
    "qa_id", "corpus", "answer", "question", "question_lang", "gold_doc_id", "gold_lang",
    "gold_article", "top1_score", "top2_score", "margin", "keep", "question_ar", "question_en",
    "split", "evidence_line_id", "evidence_text_ar", "evidence_text_en", "evidence_sent_idx_ar",
    "evidence_sent_idx_en", "query_style", "question_provenance", "gen_model", "verify_model",
    "prompt_version", "answerable_ar", "answerable_en", "overlap_ar", "overlap_en",
    "verify_answer_ar", "verify_answer_en", "faithful_adapt",
]

AUDIT_COLUMNS = ["qa_id", "question_ar", "question_en", "evidence_text_ar", "evidence_text_en",
                 "HUMAN_answerable_AR_YES_NO", "HUMAN_answerable_EN_YES_NO",
                 "HUMAN_same_meaning_YES_NO", "HUMAN_natural_AR_YES_NO", "HUMAN_natural_EN_YES_NO",
                 "HUMAN_notes"]


# ======================================================================================
# Stage: report (audit sheet, README_unpc.md, build_report.md)
# ======================================================================================
def write_audit_sheet():
    qa = pd.read_parquet(UNPC / "qa.parquet")
    ver = str(qa["prompt_version"].iloc[0]) if len(qa) else PROMPT_VERSION
    is_v1 = ver in ("v1", "unpc_q_v1")
    out_name = "audit_sheet_unpc.csv" if is_v1 else f"audit_sheet_unpc_{ver}.csv"
    seed_key = "audit_sheet" if is_v1 else f"audit_sheet_{ver}"
    rows = []
    for prov in ("generated_ar", "generated_en"):
        pool = qa[qa.question_provenance == prov].sort_values("qa_id")
        n = min(50, len(pool))
        rng = rng_for(SEED, seed_key, prov)
        idx = sorted(rng.sample(range(len(pool)), n))
        rows.extend(pool.iloc[idx].to_dict("records"))
    chosen = {r["qa_id"] for r in rows}
    if len(rows) < 100:
        rest = qa[~qa.qa_id.isin(chosen)].sort_values("qa_id")
        need = min(100 - len(rows), len(rest))
        if need > 0:
            rng = rng_for(SEED, seed_key, "topup")
            idx = sorted(rng.sample(range(len(rest)), need))
            rows.extend(rest.iloc[idx].to_dict("records"))
    with open(UNPC / out_name, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(AUDIT_COLUMNS)
        for r in rows:
            w.writerow([r["qa_id"], r["question_ar"], r["question_en"], r["evidence_text_ar"],
                        r["evidence_text_en"]] + [""] * 6)
    print(f"wrote {UNPC / out_name} ({len(rows)} rows)")


def write_reports():
    sel = json.loads((UNPC / "selection.json").read_text(encoding="utf-8"))
    corpus = pd.read_parquet(UNPC / "corpus.parquet")
    qa = pd.read_parquet(UNPC / "qa.parquet")
    run = json.loads((UNPC / "questions_run.json").read_text(encoding="utf-8"))
    log = list(_read_jsonl(UNPC / "qa_log.jsonl"))
    logs_df = pd.DataFrame(log)
    cfg = config_dict()
    usage = _usage_totals()

    # ---------- kept questions per document (all selected documents, also those with 0) ----------
    docs_meta = pd.DataFrame(sel["docs"])
    docs_all = docs_meta[["doc_id", "doc_seq", "symbol", "year_bin", "family", "doc_type"]].copy()
    per_doc = docs_all.merge(qa.groupby("gold_doc_id").size().rename("n_kept"),
                             left_on="doc_id", right_index=True, how="left")
    pv_tab = pd.crosstab(qa.gold_doc_id, qa.question_provenance)
    st_tab = pd.crosstab(qa.gold_doc_id, qa.query_style)
    for col, tab in (("generated_ar", pv_tab), ("generated_en", pv_tab), ("natural", st_tab), ("keyword", st_tab)):
        ser = tab[col] if col in tab.columns else pd.Series(dtype="int64")
        per_doc[col] = per_doc["doc_id"].map(ser).fillna(0).astype(int)
    per_doc["n_kept"] = per_doc["n_kept"].fillna(0).astype(int)
    per_doc.to_csv(UNPC / "questions_per_doc.csv", index=False, encoding="utf-8")
    print("wrote", UNPC / "questions_per_doc.csv")

    # ---------- build_report.md ----------
    lines = ["# UNPC build report", ""]
    lines += ["## Document selection (survival counts)", "",
              "| step | docs in | docs out | lines in / out | notes |", "|---|---|---|---|---|"]
    for s in sel["steps"]:
        notes = []
        if "n_below" in s:
            notes.append(f"dropped below {s['dropped_below']} tokens: {s['n_below']}; above {s['dropped_above']}: {s['n_above']}")
        if "pairs_in" in s:
            notes.append(f"pairs {s['pairs_in']} -> removed {s['pairs_removed']}; rule hits {s['rule_hits']}; "
                         f"docs dropped after cleaning: short {s['dropped_after_cleaning_short']}, tokens {s['dropped_after_cleaning_tokens']}")
        if s["rule"] == "e_near_duplicates":
            for p in s.get("pairs", [])[:10]:
                notes.append(f"{p['path']} dup of {p['dup_of']} (jaccard {p['jaccard']})")
        if s["rule"] == "f_stratified_sample":
            notes.append("cells: " + ", ".join(f"{k}: {v['sampled']}/{v['available']}" for k, v in s["cells"].items()))
        lines.append(f"| {s['rule']} | {s.get('docs_in','')} | {s.get('docs_out','')} | "
                     f"{s.get('lines','')} | {'; '.join(notes)} |")

    docs_meta = pd.DataFrame(sel["docs"])
    lines += ["", "## Final documents (300 pairs)", "",
              f"- sentences per doc: min {docs_meta.n_sentences.min()}, median {int(docs_meta.n_sentences.median())}, "
              f"max {docs_meta.n_sentences.max()}",
              f"- tokens (e5-large) per doc, Arabic: min {docs_meta.n_tokens_e5_ar.min()}, "
              f"p10 {int(np.percentile(docs_meta.n_tokens_e5_ar, 10))}, median {int(docs_meta.n_tokens_e5_ar.median())}, "
              f"p90 {int(np.percentile(docs_meta.n_tokens_e5_ar, 90))}, max {docs_meta.n_tokens_e5_ar.max()}",
              f"- tokens (e5-large) per doc, English: min {docs_meta.n_tokens_e5_en.min()}, "
              f"p10 {int(np.percentile(docs_meta.n_tokens_e5_en, 10))}, median {int(docs_meta.n_tokens_e5_en.median())}, "
              f"p90 {int(np.percentile(docs_meta.n_tokens_e5_en, 90))}, max {docs_meta.n_tokens_e5_en.max()}",
              "", "Distribution by year bin x symbol family:", "",
              "| year bin | " + " | ".join(FAMILIES) + " | total |",
              "|---|" + "---|" * (len(FAMILIES) + 1)]
    ct = pd.crosstab(docs_meta.year_bin, docs_meta.family)
    for yb in [b[0] for b in YEAR_BINS]:
        row = [str(int(ct.loc[yb, f])) if (yb in ct.index and f in ct.columns) else "0" for f in FAMILIES]
        lines.append(f"| {yb} | " + " | ".join(row) + f" | {sum(map(int, row))} |")
    lines += ["", "doc_type:", "", "| doc_type | docs |", "|---|---|"]
    for k, v in docs_meta.doc_type.value_counts().sort_index().items():
        lines.append(f"| {k} | {v} |")
    lines += ["", f"years: {int(docs_meta.year.min())}-{int(docs_meta.year.max())}; docs per year: "
              + ", ".join(f"{y}:{n}" for y, n in docs_meta.year.value_counts().sort_index().items()), ""]

    lines += ["## Questions", ""]
    lines.append(f"- kept: {len(qa)} over {qa.gold_doc_id.nunique()} documents; split: "
                 + ", ".join(f"{k} {v}" for k, v in qa.split.value_counts().sort_index().items()))
    lines.append("- provenance: " + ", ".join(f"{k} {v}" for k, v in qa.question_provenance.value_counts().sort_index().items()))
    lines.append("- style: " + ", ".join(f"{k} {v}" for k, v in qa.query_style.value_counts().sort_index().items()))
    lines.append("- per provenance x style: " + ", ".join(
        f"{p}/{s} {n}" for (p, s), n in qa.groupby(["question_provenance", "query_style"]).size().items()))
    lines.append("- per language of the query columns: question_ar filled for all rows, question_en filled for all rows")
    lines.append("- per doc: max questions " + str(int(qa.groupby("gold_doc_id").size().max())) +
                 f", median {qa.groupby('gold_doc_id').size().median():.0f}; docs with questions by year bin: "
                 + ", ".join(f"{k} {v}" for k, v in docs_meta.set_index("doc_id").loc[
                     qa.gold_doc_id.unique(), "year_bin"].value_counts().sort_index().items()))
    lines.append("- overlap (3-gram Jaccard): AR median %.3f, max %.3f; EN median %.3f, max %.3f" % (
        qa.overlap_ar.median(), qa.overlap_ar.max(), qa.overlap_en.median(), qa.overlap_en.max()))
    va_ar = qa.verify_answer_ar.astype(str).str.strip()
    va_en = qa.verify_answer_en.astype(str).str.strip()
    lines.append(f"- verify_v2 columns: verify_answer_ar non-empty {int((va_ar != '').sum())}/{len(qa)}, "
                 f"verify_answer_en non-empty {int((va_en != '').sum())}/{len(qa)}, "
                 f"faithful_adapt True {int(qa.faithful_adapt.astype(bool).sum())}/{len(qa)}")
    wcr = pd.to_numeric(logs_df.get("word_count_ratio", pd.Series(dtype=float)), errors="coerce").dropna() \
        if len(logs_df) else pd.Series(dtype=float)
    if len(wcr):
        lines.append(f"- word-count ratio ar/en over candidates that reached local checks: min {wcr.min():.3f}, "
                     f"median {wcr.median():.3f}, max {wcr.max():.3f} (allowed [{WORD_RATIO_LO}, {WORD_RATIO_HI}])")
    af_cols = [c for c in ("answer_f1_ar", "answer_f1_en") if c in logs_df.columns]
    for col in af_cols:
        s = pd.to_numeric(logs_df[col], errors="coerce").dropna()
        if len(s):
            lines.append(f"- {col} (verifier vs generator answer, same language): n={len(s)}, "
                         f"min {s.min():.3f}, median {s.median():.3f}, max {s.max():.3f}, "
                         f">= {ANSWER_F1_MIN}: {int((s >= ANSWER_F1_MIN).sum())} (accepted by F1)")

    oc_all = run["outcomes"]
    lines += ["", "### Counts per verification rule (v2; rejected = candidates stopped by that rule)", "",
              "| rule | rejected |", "|---|---|"]
    rule_rows = [
        ("anchor rule: bare meeting header / date / place / list lead-in (v2)", "rejected_anchor_header"),
        ("fact-bearing judge: not fact-bearing", "rejected_not_fact_bearing"),
        ("fact-bearing judge: parse failure", "rejected_fact_parse"),
        ("word count 3-25", "rejected_word_count_ar", "rejected_word_count_en"),
        ("word-count ratio ar/en in [0.5, 2.0] (v2)", "rejected_word_count_ratio"),
        ("script purity (v2)", "rejected_script_purity_ar", "rejected_script_purity_en"),
        ("deictic wording (v2)", "rejected_deictic_ar", "rejected_deictic_en"),
        ("language ID fastText >= 0.8", "rejected_language_id_ar", "rejected_language_id_en"),
        ("lexical overlap 3-gram Jaccard <= 0.30", "rejected_lexical_overlap_ar", "rejected_lexical_overlap_en"),
        ("evidence unique across documents", "rejected_evidence_shared"),
        ("(a) independent answer: not answerable", "rejected_not_answerable_ar", "rejected_not_answerable_en"),
        ("(a) independent answer: wrong sentence index", "rejected_wrong_index_ar", "rejected_wrong_index_en"),
        ("(a) independent answer: parse failure", "rejected_verify_parse_ar", "rejected_verify_parse_en"),
        ("(a) answer agreement: same-answer parse failure", "rejected_same_answer_parse_ar",
         "rejected_same_answer_parse_en"),
        ("(a) answer agreement: answer mismatch", "rejected_answer_mismatch_ar", "rejected_answer_mismatch_en"),
        ("(b) presupposition: assumes unstated facts", "rejected_presupposition_ar", "rejected_presupposition_en"),
        ("(b) presupposition: parse failure", "rejected_presupposition_parse_ar", "rejected_presupposition_parse_en"),
        ("(c) specificity: insufficient", "rejected_insufficient_specificity_ar",
         "rejected_insufficient_specificity_en"),
        ("(c) specificity: parse failure", "rejected_specificity_parse_ar", "rejected_specificity_parse_en"),
        ("(d) Arabic fluency: rejected (v2)", "rejected_arabic_fluency"),
        ("(d) Arabic fluency: parse failure (v2)", "rejected_fluency_parse"),
        ("(e) adaptation faithfulness: unfaithful (v2)", "rejected_unfaithful_adapt"),
        ("(e) adaptation faithfulness: back-translation parse failure (v2)", "rejected_backtrans_parse"),
        ("(e) adaptation faithfulness: judge parse failure (v2)", "rejected_faithful_parse"),
    ]
    for label, *keys in rule_rows:
        lines.append(f"| {label} | {int(sum(int(oc_all.get(k, 0)) for k in keys))} |")
    lines.append(f"| kept | {int(run['n_kept'])} |")
    policy = {k: int(v) for k, v in oc_all.items() if k.startswith("not_kept_")}
    if policy:
        lines.append("- not accepted by policy (not rule failures): "
                     + ", ".join(f"{k} {v}" for k, v in sorted(policy.items())))
    lines.append(f"- stop reason: {run.get('stop_reason', '')}; target met: {run.get('target_met')}")
    lines += ["", "### Candidate outcomes (every drawn anchor / generated item, cumulative over rounds)", "",
              "| outcome | count |", "|---|---|"]
    for k, v in sorted(run["outcomes"].items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"| {k} | {v} |")
    lines += ["", f"rounds run: {run['rounds_run']}; runtime of questions stage: {run['runtime_seconds']} s", ""]

    # ---------- kept questions per document ----------
    n_q = max(1, len(qa))
    lines += ["### Kept questions per document", "",
              f"- documents with >=1 kept question: {int((per_doc.n_kept > 0).sum())} / {len(per_doc)}; "
              f"min {int(per_doc.n_kept.min())}, median {per_doc.n_kept.median():.0f}, "
              f"max {int(per_doc.n_kept.max())} (cap {MAX_Q_PER_DOC}); full table: questions_per_doc.csv",
              "", "| kept questions in doc | documents |", "|---|---|"]
    for k in range(0, MAX_Q_PER_DOC + 1):
        lines.append(f"| {k} | {int((per_doc.n_kept == k).sum())} |")
    zero = per_doc[per_doc.n_kept == 0]
    if len(zero):
        lines += ["", "Documents with 0 kept questions (doc_seq/symbol/doc_type): "
                  + ", ".join(f"{int(r.doc_seq)}/{r.symbol or '?'}/{r.doc_type}" for r in zero.itertuples())]
    lines += ["", "| doc_type | docs | docs with >=1 kept | kept questions | mean per doc |", "|---|---|---|---|---|"]
    for dt, g in per_doc.groupby("doc_type"):
        lines.append(f"| {dt} | {len(g)} | {int((g.n_kept > 0).sum())} | {int(g.n_kept.sum())} | {g.n_kept.mean():.2f} |")

    # ---------- keyword / natural split ----------
    n_nat = int((qa.query_style == "natural").sum())
    n_kw = int((qa.query_style == "keyword").sum())
    lines += ["", "### Keyword / natural split", "",
              f"- natural: {n_nat} ({100 * n_nat / n_q:.1f}%), keyword: {n_kw} ({100 * n_kw / n_q:.1f}%)",
              "", "| provenance | natural | keyword | total |", "|---|---|---|---|"]
    ct_ps = pd.crosstab(qa.question_provenance, qa.query_style)
    for prov in sorted(qa.question_provenance.unique()):
        nn = int(ct_ps.loc[prov, "natural"]) if "natural" in ct_ps.columns else 0
        kk = int(ct_ps.loc[prov, "keyword"]) if "keyword" in ct_ps.columns else 0
        lines.append(f"| {prov} | {nn} | {kk} | {nn + kk} |")

    # ---------- provenance balance ----------
    pv_c = qa.question_provenance.value_counts().to_dict()
    p_ar = int(pv_c.get("generated_ar", 0))
    p_en = int(pv_c.get("generated_en", 0))
    p_diff = abs(p_ar - p_en)
    p_tol = PROVENANCE_TOL * len(qa)
    lines += ["", "### Provenance balance", "",
              f"- generated_ar: {p_ar} ({100 * p_ar / n_q:.1f}%), generated_en: {p_en} ({100 * p_en / n_q:.1f}%); "
              f"difference {p_diff} = {100 * p_diff / n_q:.1f}% of total; allowed ±{int(PROVENANCE_TOL * 100)}% "
              f"= ±{p_tol:.1f} questions -> {'PASS' if p_diff <= p_tol + 1e-9 else 'FAIL'}",
              "- origin language (question_lang): "
              + ", ".join(f"{k} {v}" for k, v in qa.question_lang.value_counts().sort_index().items())]

    # ---------- rejection reasons per language ----------
    lines += ["", "### Rejection reasons per language (verification check that failed, ar / en side)", "",
              "| reason | ar | en | total |", "|---|---|---|---|"]
    for base in ("rejected_word_count", "rejected_script_purity", "rejected_deictic", "rejected_language_id",
                 "rejected_lexical_overlap", "rejected_not_answerable", "rejected_wrong_index",
                 "rejected_verify_parse", "rejected_same_answer_parse", "rejected_answer_mismatch",
                 "rejected_presupposition", "rejected_presupposition_parse", "rejected_insufficient_specificity",
                 "rejected_specificity_parse"):
        a = int(run["outcomes"].get(f"{base}_ar", 0))
        e = int(run["outcomes"].get(f"{base}_en", 0))
        lines.append(f"| {base} | {a} | {e} | {a + e} |")
    lines += ["", "Within each rule the ar side is checked before the en side and a rejected item skips all later "
              "checks, so a failure on one side hides the later checks for that item.", ""]
    lines += ["### Rejection reasons per language side x provenance", "",
              "| outcome | generated_ar candidates | generated_en candidates |", "|---|---|---|"]
    if len(logs_df) and "provenance" in logs_df.columns and "outcome" in logs_df.columns:
        oc = pd.crosstab(logs_df["outcome"].astype(str), logs_df["provenance"].astype(str))
        lang_like = [o for o in oc.index if o.endswith("_ar") or o.endswith("_en")]
        for o in sorted(lang_like, key=lambda o: (-int(oc.loc[o].sum()), o)):
            ga = int(oc.loc[o].get("generated_ar", 0))
            ge = int(oc.loc[o].get("generated_en", 0))
            lines.append(f"| {o} | {ga} | {ge} |")
    lines += ["", "### Rejection reasons not tied to a language side", "", "| outcome | count |", "|---|---|"]
    for k, v in sorted(run["outcomes"].items(), key=lambda kv: (-kv[1], kv[0])):
        if not (k.endswith("_ar") or k.endswith("_en")):
            lines.append(f"| {k} | {v} |")
    lines.append("")

    # ---------- JSON parse-failure rate ----------
    ps = run.get("parse_stats") or {}
    lines += ["### JSON parse-failure rate", "",
              "Structured calls (fact, generate, adapt, verify_answer, same_answer, presupposition, specificity, "
              "fluency, back-translation, faithfulness judge) are retried up to 2 times (nonce 1, 2) when the "
              "reply is not valid JSON in the required schema; a final failure rejects the item.", "",
              "| stage | calls | first-attempt parse failures | rate | final failures after 2 retries | rate |",
              "|---|---|---|---|---|---|"]
    keys = list(PARSE_STATS_KEYS) + [k for k in ps if k not in PARSE_STATS_KEYS]
    any_row = False
    for key in keys:
        d = ps.get(key)
        if d is None:
            continue
        any_row = True
        att = int(d.get("attempted", 0))
        ff = int(d.get("parse_fail_first", 0))
        ffin = int(d.get("parse_fail_final", 0))
        lines.append(f"| {key} | {att} | {ff} | {100 * ff / max(1, att):.2f}% | {ffin} | "
                     f"{100 * ffin / max(1, att):.2f}% |")
    if not any_row:
        lines.append("| (no parse_stats recorded in questions_run.json) | | | | | |")
    lines.append("")

    lines.append("### Local filters (diagnostics over all candidates that reached each stage)")
    if len(logs_df):
        for col in ("overlap_ar", "overlap_en", "word_count_ratio", "word_count_ar", "word_count_en",
                    "answer_f1_ar", "answer_f1_en", "lid_prob_ar", "lid_prob_en"):
            if col in logs_df:
                s = pd.to_numeric(logs_df[col], errors="coerce").dropna()
                if len(s):
                    lines.append(f"- {col}: n={len(s)}, min {s.min():.3f}, median {s.median():.3f}, "
                                 f"max {s.max():.3f}")
    lines += ["", "## LLM usage", "",
              f"- backend: {run['backend']}{' (4-bit NF4)' if run.get('load_in_4bit') else ''}; "
              f"generator: {run['gen_model']}; verifier: {run['verify_model']}; "
              f"prompt_version: {run['prompt_version']}",
              f"- calls: {usage['calls']}; prompt tokens: {usage['prompt_tokens']:,}; "
              f"completion tokens: {usage['completion_tokens']:,}; total: {usage['total_tokens']:,}; "
              f"wall time in calls: {usage['seconds']} s",
              "", "| tag | calls | prompt tokens | completion tokens |", "|---|---|---|---|"]
    for k, v in usage["by_tag"].items():
        lines.append(f"| {k} | {v['calls']} | {v['prompt_tokens']:,} | {v['completion_tokens']:,} |")
    lines += ["", "Cost: all components are free (local / HPC GPU and free-tier APIs); see README_unpc.md. "
              "Token counts come from the backend usage fields when reported, else from backend token counts.", ""]
    (UNPC / "build_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", UNPC / "build_report.md")

    # ---------- README_unpc.md ----------
    qa_v1_path = UNPC / "qa_v1.parquet"
    v1_rows = len(pd.read_parquet(qa_v1_path, columns=["qa_id"])) if qa_v1_path.exists() else ""
    rd = f"""# UNPC parallel Arabic-English retrieval benchmark (data card)

This directory holds a second, independent test corpus for the chunking x language study:
300 document pairs from the **United Nations Parallel Corpus v1.0**, aligned sentence by
sentence, with {len(qa)} LLM-written and machine-verified questions in Arabic and English
(prompt_version {PROMPT_VERSION}; the earlier v1 questions are kept in `qa_v1.parquet`).

## Source and acknowledgement

- Documents: **United Nations Parallel Corpus v1.0** (plain-text ar-en bitext, files
  `UNv1.0.ar-en.en`, `UNv1.0.ar-en.ar`, `UNv1.0.ar-en.ids`), downloaded from
  https://www.un.org/dgacm/en/content/uncorpus/Download (parts `UNv1.0.ar-en.tar.gz.00`,
  `UNv1.0.ar-en.tar.gz.01`). Official UN documents, 1990-2014, manually translated by the UN.
- **The United Nations must be acknowledged as the source of the information** (requirement
  stated in the corpus DISCLAIMER). UN documents are not copyrighted; the corpus is free.
- Citation: Ziemski, M., Junczys-Dowmunt, M., and Pouliquen, B. (2016). *The United Nations
  Parallel Corpus*, Proceedings of LREC 2016, Portoroz, Slovenia.
  https://www.un.org/dgacm/sites/www.un.org.dgacm/files/files/UNCORPUS/un.pdf
- An LLM was used to write questions/answers and to verify them; **no document text was
  generated or rewritten by an LLM**. Sentence texts are verbatim from the UN corpus after
  removing boilerplate line pairs (rule-based, see below).

## Files

| file | rows | description |
|---|---|---|
| `corpus.parquet` | {len(corpus)} | 300 documents x 2 languages. Columns: `doc_id` (`unpc:<year>-<symbol path>`), `corpus` (`unpc`), `lang` (`ar`/`en`), `title` (the UN document symbol; the bitext carries no titles), `text` (= sentence texts joined by `"\\n\\n"`), `n_articles` (0), `source` (`un_official`), `n_sentences`, `n_tokens_e5` (e5-large tokenizer over `text`), `year` (1990-2014), `symbol`, `doc_type` (`document`, `summary_record`, `verbatim_record`, `working_paper`, `draft_proposal`, `information_note`). |
| `sentences.parquet` | {len(pd.read_parquet(UNPC / 'sentences.parquet'))} | One row per aligned sentence per language: `doc_id, lang, sent_idx, line_id, text`. `line_id = "<doc_id>:L<sent_idx:05d>"` is identical for the Arabic and English sentence of a pair. |
| `qa.parquet` | {len(qa)} | Kept questions only (prompt_version `{PROMPT_VERSION}`). Columns: `qa_id` (`unpc:<doc_seq:03d>:s<sent_idx:05d>`), `corpus` (`unpc`), `answer` (origin-language answer), `question` (= `question_ar` or `question_en` in the origin language), `question_lang` (origin language), `gold_doc_id`, `gold_lang` (= origin language; the gold document exists in both languages), `gold_article` (`""`), `top1_score`/`top2_score`/`margin` (NaN, not applicable), `keep` (True), `question_ar`, `question_en`, `split` (`dev`/`test`), `evidence_line_id`, `evidence_text_ar`, `evidence_text_en` (exact sentence texts from `sentences.parquet`), `evidence_sent_idx_ar`, `evidence_sent_idx_en`, `query_style` (`natural`/`keyword`), `question_provenance` (`generated_ar`/`generated_en`; the other language is adapted, not translated), `gen_model`, `verify_model`, `prompt_version` (`v2`), `answerable_ar`, `answerable_en`, `overlap_ar`, `overlap_en`, `verify_answer_ar`, `verify_answer_en` (blind verifier answers, non-empty), `faithful_adapt` (True: back-translation judged to keep the same information need). |
| `qa_v1.parquet` | {v1_rows} | Superseded `prompt_version` v1 questions (produced with 7B 4-bit models), kept for comparison; not used by the benchmark. v1 side files are kept as `qa_v1_log.jsonl`, `questions_run_v1.json`, `build_report_v1.md`, `questions_per_doc_v1.csv`, `README_unpc_v1.md`. |
| `audit_sheet_unpc_v2.csv` | 100 | UTF-8 with BOM; 50 rows `generated_ar` + 50 rows `generated_en` drawn at random from `qa.parquet` (seed {SEED}, key `audit_sheet_v2`); columns `{', '.join(AUDIT_COLUMNS)}`; the six HUMAN_* columns are empty for hand review. The v1 sheet is kept unchanged as `audit_sheet_unpc.csv`. |
| `questions_per_doc.csv` | {len(per_doc)} | one row per selected document: `doc_id, doc_seq, symbol, year_bin, family, doc_type, n_kept, generated_ar, generated_en, natural, keyword` (kept questions per document, including documents with 0). |
| `README_unpc.md` | | this data card |
| `build_report.md` | | stage survival counts, percentiles, rejection reasons, LLM usage |
| `selection.json`, `estimate.json`, `qa_log.jsonl`, `questions_run.json`, `llm_usage.jsonl`, `progress.log`, `model_check.json` | | full logs (every drawn anchor / generated item with its outcome); `progress.log` = one line per 50 new LLM calls |
| `llm_cache/` | | one JSON per LLM call, keyed by sha1(model|temperature|max_tokens|nonce|prompt); makes every stage resumable |
| `smoke/` | | `--limit-docs N` smoke run only: `qa.parquet`, `qa_log.jsonl`, `questions_run.json`, `smoke_summary.json` (measured speed, GPU memory, projected full-run time); not used by the real `qa.parquet` |
| `work/`, `raw/` | | intermediates and raw downloads (raw is git-ignored; not needed to use the data) |

## Corpus construction (exact thresholds)

Source archive: `UNv1.0.ar-en` plain bitext, 18,539,207 sentence pairs in 111,241 documents.
A document is identified by its symbol path in `UNv1.0.ar-en.ids`; sentences keep their corpus order.

1. **Alignment (a).** Both language versions exist on every line and every line of the
   document is 1-to-1 aligned (`ar:<s>:<sub>` and `en:<s>:<sub>` tokens, single pair per line);
   sentence ids strictly increase in both languages. The document needs >= {MIN_SENTENCES} aligned pairs.
2. **Size (b).** >= {MIN_TOKENS} and <= {MAX_TOKENS} tokens in BOTH languages, tokenizer
   `{TOKENIZER_NAME}` applied to `"\\n\\n".join(sentences)`.
3. **Language-length sanity (c).** Arabic/English token ratio in [{TOKEN_RATIO_LO}, {TOKEN_RATIO_HI}];
   >= {int(CHAR_RATIO_MIN_SHARE * 100)}% of aligned pairs with Arabic/English character-length ratio in
   [{CHAR_RATIO_LO}, {CHAR_RATIO_HI}]; at most {int(MAX_IDENTICAL_SHARE * 100)}% of aligned pairs identical
   character-for-character (untranslated).
4. **Boilerplate removal (d).** The same deterministic rules are applied to both languages; the aligned
   pair is removed in both languages if either side triggers (alignment stays 1-to-1). Rules:
   `b1_symbol` bare document symbols / UN codes (`A/RES/...`, `A/63/PV.71`, `E/CN.4/...`, `GE.xx-xxxxx`, `V.xx-xxxxxx`);
   `b2_header` page header/footer words (`Distr.`, `General`, `Restricted`, `Limited`, `Original: ...`, `Page N`, `N pages`, Arabic equivalents);
   `b3_toc` table of contents (`Contents` / `المحتويات` heading plus following lines up to 15 until the first sentence-final punctuation or >30-word line);
   `b4_repeated` a line repeated more than 3 times in the same document (case-folded, either language);
   `b5_short_numeric` fewer than 4 letters in either language, or more than 50% non-letter non-space characters in either language;
   `b6_date_header` a date-only line within the first 21 sentences of a document whose first 25 sentences contain a `b1`/`b2` hit.
   After removal each document must still satisfy >= {MIN_SENTENCES} pairs and [{MIN_TOKENS}, {MAX_TOKENS}] tokens per language.
5. **Near-duplicate control (e).** 5-sentence word shingles of the English side (NFKC, case-fold, non-alphanumerics to space),
   128-hash bottom-k MinHash signatures (blake2b), exact Jaccard >= {DUP_JACCARD} means duplicate; documents are visited
   by decreasing sentence count and the later one is dropped.
6. **Stratified sample (f).** {TARGET_DOCS} documents drawn proportionally (largest remainder) over
   year bin ({', '.join(b[0] for b in YEAR_BINS)}) x symbol family (A, S, E, other); within each cell
   uniformly at random with `random.Random(sha1("seed|sample|yearbin|family"))`, seed {SEED}.

`doc_type` is derived from the symbol path: `resolution` (no document in the final sample),
`verbatim_record` (`PV.*`), `summary_record` (`SR.*`), `working_paper` (`WP`), `draft_proposal` (`DP`), `information_note` (`INF`), else `document`.

## Questions (LLM-written, machine-verified)

Only the questions and short answers are LLM output; all evidence is from the documents.

1. **Anchors.** For each document and round r (r = 0..{ANCHOR_ROUNDS - 1}) the sentence range is split into 4 quartiles;
   {ANCHORS_PER_QUARTILE} unused sentences per quartile are drawn with `random.Random(sha1("{SEED}|anchor|<doc_id>|r"))`.
   Anchors already drawn in earlier rounds are excluded. An anchor is kept only if it has {ANCHOR_TOK_LO}-{ANCHOR_TOK_HI} e5 tokens
   in BOTH languages, does not start with a preambular/administrative formula in either language
   (`Recalling...`, `Taking note...`, `Adopted by...`, Arabic `وإذ/إذ/ولما/وبينما/حيث ...`), is not a bare meeting
   header/date/place or a list lead-in ending with `:` in either language (v2 rule `is_anchor_header`, e.g.
   `Held at Headquarters, New York, on ...`, `The meeting was called to order at ...`), and an LLM judge marks it
   **fact-bearing** (named entity, number, date, decision, obligation, definition, or specific action).
2. **Origin and style.** `origin = Arabic if sha1(qa_id) % 2 == 0 else English`; `style = natural if sha1(qa_id + "|style") % 2 == 0 else keyword`.
3. **Generation** (temperature {run.get('temperature_gen', 0.7)}). The generator sees the anchor sentence plus {CONTEXT_WINDOW} neighbouring
   sentences on each side in the origin language (numbered) and writes ONE query + short answer in the origin language, following
   the prompt in `prompt_generate`: self-contained, answerable from the anchor sentence alone, must not assume any fact not
   stated in the anchor sentence, never refers to `this`/`that`/`the document`/`the report`/`the study`, names the specific
   subject (organisation, topic, year) so the passage can be identified among thousands of UN documents, max 3 consecutive
   copied words, no document symbols, only the requested language and script, requested style (v2 rules).
4. **Adaptation** ({run.get('temperature_gen', 0.7)}). The generator sees the origin query, the answer and the window in the other language
   and expresses the same information need naturally in that language (explicitly not a literal translation), following the
   same v2 rules (no unstated facts, no deictic references, specific subject, requested language and script), and the result
   is checked for faithfulness in 5(e).
5. **Verification (v2)** (all checks per language; ALL must pass; a failure rejects the candidate at that stage; temperature 0):
   - deterministic: {WORD_COUNT_LO}-{WORD_COUNT_HI} whitespace words per question; word-count ratio ar/en in
     [{WORD_RATIO_LO}, {WORD_RATIO_HI}]; **script purity**: Arabic characters only Arabic letters/diacritics, digits, spaces and
     punctuation `؟ ، ؛ . , : ; - / ( ) % " '` (Latin only as standalone uppercase acronyms of 2-8 letters such as UN, UNHCR,
     OHCHR; no other script), English characters only Latin script letters (ASCII) and ASCII digits/punctuation/spaces (no Arabic
     or other scripts); **deictic filter**: English `this/that/these/those/the document/the report/the resolution/the study/the
     paper`, Arabic `هذا هذه هذان ذلك تلك المذكور الوثيقة التقرير` (with attached و/ف/ب/ك/ل clitics); fastText `{LID_MODEL_NAME}`
     language id == target language and probability >= {LID_MIN}; lexical overlap with the evidence sentence <= {OVERLAP_MAX}:
     Jaccard of word 3-grams after Arabic normalisation (remove tashkeel/tatweel; alef forms -> ا; ى -> ي; ة -> ه; ؤ -> و; ئ -> ي;
     NFKC; case-fold); normalised evidence text does not occur in any other selected document (full-document substring check,
     both languages).
   - (a) **Independent answer** (verify model `{run['verify_model']}`, prompt `prompt_verify_answer`): sees only the ±{CONTEXT_WINDOW}
     window and the question (no anchor index) and returns `answer` + `evidence_sentence_index`; accepted only if
     `evidence_sentence_index` == anchor position AND the verifier's answer agrees with the generator's answer (same-language
     normalised token F1 >= {ANSWER_F1_MIN}, or a second short call `prompt_same_answer` answers yes; cross-language answers
     always use the LLM judge).
   - (b) **Presupposition** (`prompt_presupposition`): "Does the question assume facts that are not stated in the passage?"
     yes/no -> reject "yes".
   - (c) **Specificity** (`prompt_specificity`): "Would this question identify this passage among thousands of different UN
     documents?" yes/no -> reject "no".
   - (d) **Arabic fluency** (`prompt_arabic_fluency`): "Is this a fluent, grammatical Modern Standard Arabic search query?"
     yes/no -> reject "no".
   - (e) **Adaptation faithfulness** (`prompt_backtranslate` + `prompt_faithful`): back-translate the adapted question into the
     origin language with the verifier, then ask whether the adapted question expresses the same information need as the origin
     question (yes/no) -> reject "no".
   The kept rows store `verify_answer_ar`, `verify_answer_en` and `faithful_adapt` (True).
6. **Acceptance.** At most {MAX_Q_PER_DOC} kept questions per document. Rounds continue (new anchors, max {ANCHOR_ROUNDS} rounds)
   until at least {TARGET_QUESTIONS} questions over at least {MIN_DOCS_WITH_QUESTIONS} documents are kept and provenance shares
   are balanced within ±{int(PROVENANCE_TOL * 100)}% (accepted set); style shares are near 50/50 by construction. If the target is
   reached while provenance is imbalanced, further candidates are accepted only from the minority provenance until the balance
   condition holds. If fewer than {TARGET_QUESTIONS} questions are kept after {ANCHOR_ROUNDS} rounds, the run stops and the
   counts are reported; no rule is relaxed.
7. **Split.** `split = dev if int(sha1("split|" + doc_id)[:8], 16) % 10000 < 2000 else test` - split by document (20% dev), so no document
   appears in both splits. Note: `src/sc/evalrun.py:load_queries` recomputes a `split` column from `qa_id`; for this benchmark the stored
   `split` column must be used instead (document-level split).

## Models, versions, seeds

- Generator: `{run['gen_model']}` (backend: {run['backend']}); verifier: `{run['verify_model']}`; prompt version `{PROMPT_VERSION}`.
- Weight format: {'4-bit NF4 (bitsandbytes), `load_in_4bit = true` in questions_run.json' if run.get('load_in_4bit') else 'bf16 / model default (`load_in_4bit = false`)'}.
- v2 model policy: generator `{REQUIRED_GEN_MODEL}` and verifier `{REQUIRED_VERIFY_MODEL}` (different model families);
  7B-class models are refused by the script. The previous v1 run used 7B 4-bit models and is kept in `qa_v1.parquet`.
- Chunk-tokenizer and token counts: `{TOKENIZER_NAME}`; language ID: fastText `{LID_MODEL_NAME}`.
- Seeds: `SEED = {SEED}`; all derived RNGs are `random.Random(int(sha1(key)[:16], 16))` with explicit string keys documented above.
- LLM cache: `llm_cache/<sha1(model|temp|max_tokens|nonce|prompt)[:32]>.json`; `nonce>0` is only used for parse-failure retries.

## How to reproduce

```bash
python scripts/build_unpc.py --stage download   # fetches archive parts + lid model into data/unpc/raw (skipped if present)
python scripts/build_unpc.py --stage corpus     # selection -> corpus.parquet, sentences.parquet, selection.json
python scripts/build_unpc.py --stage estimate   # anchor candidates + call/token/hour estimate (no LLM calls)
# questions on a GPU machine (HF backend swaps the two models on and off the GPU; see RUN_ON_CLUSTER.md):
python scripts/build_unpc.py --stage questions --backend hf \\
    --gen-model Qwen/Qwen2.5-14B-Instruct --verify-model mistralai/Mistral-Nemo-Instruct-2407 \\
    --load-in-4bit --batch-size 8 --max-rounds 4 --target 800
#   smoke test first (first 5 docs, outputs to data/unpc/smoke/, prints speed + projected time): add --limit-docs 5 --max-rounds 1
#   the first v2 run renames an existing v1 data/unpc/qa.parquet to data/unpc/qa_v1.parquet (v1 side files -> *_v1.*)
#   or --backend api with UNPC_API_KEY / UNPC_API_BASE set in the environment (key is read from the env var, never printed)
python scripts/build_unpc.py --stage report     # qa.parquet -> audit_sheet_unpc_v2.csv, README_unpc.md, build_report.md
python -m pytest tests/test_unpc_schema.py -q
```

All stages are deterministic given the cache and resumable: finished LLM calls are replayed from `llm_cache/`
(interrupted runs continue where they stopped; progress is logged every 50 new calls to `progress.log`).

## Notes and limitations

- The bitext has no document titles; `title` is the UN symbol.
- Documents are real UN documents of very different genres (reports, summary records, notes); `doc_type` and `symbol` record this.
- The evidence sentence is one aligned sentence pair; passage-level relevance in evaluation should use doc-level gold plus
  the evidence sentence / line_id for passage-level analysis.
- The archive header block is imperfectly aligned in a few documents (dates or symbols swapped between languages);
  boilerplate removal drops most of these lines, and anchors are drawn from the body.
- UN editorial notes sometimes remain in the body text (not matched by the boilerplate rules); the fact-bearing judge
  avoids using them as anchors.
- v1 -> v2: `corpus.parquet`, `sentences.parquet`, the anchor sampling and the seeds are unchanged; only the question
  prompts, the anchor header rule, the local filters (word-count ratio, script purity, deictic) and the verification
  stack (blind answer + answer agreement, presupposition, specificity, Arabic fluency, back-translation faithfulness)
  changed, together with the 14B generator / Nemo verifier pair. v1 questions remain in `qa_v1.parquet`.
"""
    (UNPC / "README_unpc.md").write_text(rd, encoding="utf-8")
    print("wrote", UNPC / "README_unpc.md")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", required=True, choices=["download", "corpus", "estimate", "questions", "report"])
    ap.add_argument("--backend", default="hf", choices=["hf", "api", "stub"])
    ap.add_argument("--gen-model", default=os.environ.get("UNPC_GEN_MODEL", ""))
    ap.add_argument("--verify-model", default=os.environ.get("UNPC_VERIFY_MODEL", ""))
    ap.add_argument("--api-base", default="")
    ap.add_argument("--api-key-env", default="UNPC_API_KEY")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--load-in-4bit", action="store_true",
                    help="HF backend: load models with 4-bit NF4 quantization (bitsandbytes); the v2 14B/Nemo pair "
                         "needs ~9-12 GB VRAM per resident model, so 4-bit is the default setup on a 47 GB MIG slice")
    ap.add_argument("--gpu-min-free-gb", type=float, default=None,
                    help="HF backend: wait until at least this much GPU memory is free before loading a model "
                         "(default: 12 GB with --load-in-4bit, 34 GB otherwise); retries every 60 s")
    ap.add_argument("--target", type=int, default=TARGET_QUESTIONS)
    ap.add_argument("--max-rounds", type=int, default=ANCHOR_ROUNDS)
    ap.add_argument("--temperature-gen", type=float, default=0.7)
    ap.add_argument("--max-fact-tokens", type=int, default=300)
    ap.add_argument("--max-gen-tokens", type=int, default=300)
    ap.add_argument("--max-verify-tokens", type=int, default=120)
    ap.add_argument("--max-yesno-tokens", type=int, default=YESNO_MAX_TOKENS)
    ap.add_argument("--limit-docs", type=int, default=0,
                    help="smoke test: use only the first N selected documents, unlimited target, "
                         "write to data/unpc/smoke/ and print measured speed + projected full-run time")
    args = ap.parse_args(argv)
    if args.limit_docs and args.limit_docs < 0:
        raise SystemExit("--limit-docs must be >= 0")
    if args.load_in_4bit and args.backend != "hf":
        raise SystemExit("--load-in-4bit only applies to --backend hf")
    ensure_dirs()
    if args.stage == "download":
        download_raw()
    elif args.stage == "corpus":
        build_corpus()
    elif args.stage == "estimate":
        estimate_llm(args)
    elif args.stage == "questions":
        if args.backend == "stub" and not args.gen_model:
            args.gen_model = "stub"
        if not args.gen_model:
            raise SystemExit("--gen-model (or UNPC_GEN_MODEL) is required for --stage questions")
        if args.backend == "stub" and UNPC == ROOT / "data" / "unpc":
            raise SystemExit("the stub backend may only be used with UNPC_DIR pointing to a scratch directory")
        run_questions(args)
    elif args.stage == "report":
        write_audit_sheet()
        write_reports()


if __name__ == "__main__":
    main()
