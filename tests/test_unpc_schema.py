"""Schema and integrity tests for the UNPC benchmark files in data/unpc/.

Run:  pytest tests/test_unpc_schema.py -q
(UNPC_DIR / UNPC_LID_MODEL can point to another directory for smoke tests;
 UNPC_ALLOW_STUB=1 relaxes the "real model" guard for stub plumbing runs.)
"""
from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("UNPC_DIR", str(ROOT / "data" / "unpc")))
LID_MODEL = Path(os.environ.get("UNPC_LID_MODEL", str(DATA / "raw" / "lid.176.bin")))
ALLOW_STUB = os.environ.get("UNPC_ALLOW_STUB") == "1"

CORPUS_COLS = ["doc_id", "corpus", "lang", "title", "text", "n_articles", "source",
               "n_sentences", "n_tokens_e5", "year", "symbol", "doc_type"]
SENTENCE_COLS = ["doc_id", "lang", "sent_idx", "line_id", "text"]
QA_COLS = ["qa_id", "corpus", "answer", "question", "question_lang", "gold_doc_id", "gold_lang",
           "gold_article", "top1_score", "top2_score", "margin", "keep", "question_ar", "question_en",
           "split", "evidence_line_id", "evidence_text_ar", "evidence_text_en", "evidence_sent_idx_ar",
           "evidence_sent_idx_en", "query_style", "question_provenance", "gen_model", "verify_model",
           "prompt_version", "answerable_ar", "answerable_en", "overlap_ar", "overlap_en",
           "verify_answer_ar", "verify_answer_en", "faithful_adapt"]
AUDIT_COLS = ["qa_id", "question_ar", "question_en", "evidence_text_ar", "evidence_text_en",
              "HUMAN_answerable_AR_YES_NO", "HUMAN_answerable_EN_YES_NO",
              "HUMAN_same_meaning_YES_NO", "HUMAN_natural_AR_YES_NO", "HUMAN_natural_EN_YES_NO",
              "HUMAN_notes"]
HUMAN_COLS = AUDIT_COLS[5:]

QA_STR = ["qa_id", "corpus", "answer", "question", "question_lang", "gold_doc_id", "gold_lang",
          "gold_article", "question_ar", "question_en", "split", "evidence_line_id",
          "evidence_text_ar", "evidence_text_en", "query_style", "question_provenance",
          "gen_model", "verify_model", "prompt_version", "verify_answer_ar", "verify_answer_en"]
QA_FLOAT = ["top1_score", "top2_score", "margin", "overlap_ar", "overlap_en"]
QA_INT = ["evidence_sent_idx_ar", "evidence_sent_idx_en"]
QA_BOOL = ["keep", "answerable_ar", "answerable_en", "faithful_adapt"]

REQUIRED_GEN_MODEL = "Qwen/Qwen2.5-14B-Instruct"
REQUIRED_VERIFY_MODEL = "mistralai/Mistral-Nemo-Instruct-2407"
WORD_RATIO_LO, WORD_RATIO_HI = 0.5, 2.0


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _is_str(s: pd.Series) -> bool:
    return pd.api.types.is_string_dtype(s.dtype) or s.dtype == object


@pytest.fixture(scope="module")
def corpus() -> pd.DataFrame:
    return pd.read_parquet(DATA / "corpus.parquet")


@pytest.fixture(scope="module")
def sentences() -> pd.DataFrame:
    return pd.read_parquet(DATA / "sentences.parquet")


@pytest.fixture(scope="module")
def qa() -> pd.DataFrame:
    return pd.read_parquet(DATA / "qa.parquet")


@pytest.fixture(scope="module")
def doc_text(corpus) -> dict:
    return {(r.doc_id, r.lang): r.text for r in corpus.itertuples()}


# ----------------------------------------------------------------------------------
# files, citations
# ----------------------------------------------------------------------------------
def test_required_files_exist():
    for name in ("corpus.parquet", "sentences.parquet", "qa.parquet", "audit_sheet_unpc_v2.csv",
                 "questions_per_doc.csv", "README_unpc.md", "build_report.md"):
        p = DATA / name
        assert p.exists() and p.stat().st_size > 0, f"missing {name}"


def test_readme_acknowledges_un_and_cites_ziemski():
    txt = (DATA / "README_unpc.md").read_text(encoding="utf-8")
    assert "United Nations" in txt
    assert "Ziemski" in txt and "2016" in txt and "United Nations Parallel Corpus" in txt
    assert "acknowledge" in txt.lower()
    assert "qa_v1.parquet" in txt
    assert "audit_sheet_unpc_v2.csv" in txt


def test_qa_v1_preserved():
    if ALLOW_STUB:
        pytest.skip("stub plumbing run")
    p = DATA / "qa_v1.parquet"
    assert p.exists(), "qa_v1.parquet must be kept next to qa.parquet (v1 must not be deleted)"
    v1 = pd.read_parquet(p, columns=["prompt_version"])
    assert len(v1) > 0 and (v1["prompt_version"].astype(str) != "v2").all()


# ----------------------------------------------------------------------------------
# schemas
# ----------------------------------------------------------------------------------
def test_corpus_schema(corpus):
    assert list(corpus.columns) == CORPUS_COLS
    for c in ("doc_id", "corpus", "lang", "title", "text", "source", "symbol", "doc_type"):
        assert _is_str(corpus[c]), f"{c} should be string, got {corpus[c].dtype}"
    for c in ("n_articles", "n_sentences", "n_tokens_e5", "year"):
        assert pd.api.types.is_integer_dtype(corpus[c]), f"{c} should be integer, got {corpus[c].dtype}"
    assert not corpus.isna().any().any()


def test_sentences_schema(sentences):
    assert list(sentences.columns) == SENTENCE_COLS
    for c in ("doc_id", "lang", "line_id", "text"):
        assert _is_str(sentences[c]), f"{c} should be string, got {sentences[c].dtype}"
    assert pd.api.types.is_integer_dtype(sentences["sent_idx"])
    assert not sentences.isna().any().any()


def test_qa_schema(qa):
    assert list(qa.columns) == QA_COLS
    for c in QA_STR:
        assert _is_str(qa[c]), f"{c} should be string, got {qa[c].dtype}"
    for c in QA_FLOAT:
        assert pd.api.types.is_float_dtype(qa[c]), f"{c} should be float, got {qa[c].dtype}"
    for c in QA_INT:
        assert pd.api.types.is_integer_dtype(qa[c]), f"{c} should be integer, got {qa[c].dtype}"
    for c in QA_BOOL:
        assert pd.api.types.is_bool_dtype(qa[c]), f"{c} should be bool, got {qa[c].dtype}"
    for c in ("qa_id", "corpus", "answer", "question", "question_lang", "gold_doc_id", "gold_lang",
              "question_ar", "question_en", "split", "evidence_line_id", "evidence_text_ar",
              "evidence_text_en", "query_style", "question_provenance", "gen_model", "verify_model",
              "prompt_version", "evidence_sent_idx_ar", "evidence_sent_idx_en", "keep",
              "answerable_ar", "answerable_en", "overlap_ar", "overlap_en",
              "verify_answer_ar", "verify_answer_en", "faithful_adapt"):
        assert not qa[c].isna().any(), f"{c} has NaN"
    assert set(qa["question_lang"]) <= {"ar", "en"}
    assert set(qa["split"]) <= {"dev", "test"}
    assert set(qa["query_style"]) <= {"natural", "keyword"}
    assert set(qa["question_provenance"]) <= {"generated_ar", "generated_en"}
    assert (qa["prompt_version"].astype(str) == "v2").all(), "qa.parquet must have prompt_version = v2"


# ----------------------------------------------------------------------------------
# corpus content
# ----------------------------------------------------------------------------------
def test_corpus_two_rows_per_doc(corpus):
    assert len(corpus) % 2 == 0
    assert corpus["doc_id"].nunique() == len(corpus) // 2
    g = corpus.groupby("doc_id")["lang"].apply(lambda s: sorted(s.tolist()))
    assert g.map(lambda x: x == ["ar", "en"]).all(), "every doc must have exactly one ar and one en row"
    assert (corpus["corpus"] == "unpc").all()
    assert (corpus["n_articles"] == 0).all()
    assert (corpus["source"] == "un_official").all()
    assert corpus["doc_id"].str.startswith("unpc:").all()
    assert corpus["text"].str.len().gt(0).all()
    assert corpus["title"].str.len().gt(0).all()
    assert corpus["symbol"].str.len().gt(0).all()
    assert corpus["year"].between(1990, 2014).all()


def test_corpus_languages_agree_on_metadata(corpus):
    for col in ("title", "year", "symbol", "doc_type", "n_sentences"):
        nun = corpus.groupby("doc_id")[col].nunique()
        assert (nun == 1).all(), f"{col} differs between ar/en rows of a doc"


def test_corpus_thresholds(corpus):
    assert corpus["n_sentences"].min() >= 80
    assert corpus["n_tokens_e5"].min() >= 3000
    assert corpus["n_tokens_e5"].max() <= 40000
    p = corpus.pivot(index="doc_id", columns="lang", values="n_tokens_e5")
    ratio = p["ar"] / p["en"]
    assert ratio.between(0.6, 1.6).all(), f"token ratio out of range: {ratio.min()}..{ratio.max()}"


def test_text_equals_sentence_join(corpus, sentences):
    by = {k: g.sort_values("sent_idx")["text"].tolist() for k, g in sentences.groupby(["doc_id", "lang"])}
    for r in corpus.itertuples():
        sents = by.get((r.doc_id, r.lang))
        assert sents is not None, f"no sentences for {(r.doc_id, r.lang)}"
        assert len(sents) == r.n_sentences
        assert r.text == "\n\n".join(sents), f"text mismatch for {(r.doc_id, r.lang)}"
        assert list(r.text.split("\n\n")) == sents


def test_sentence_alignment(sentences, corpus):
    doc_ids = set(corpus["doc_id"])
    assert set(sentences["doc_id"]) == doc_ids
    assert set(sentences["lang"]) <= {"ar", "en"}
    for (did, lang), g in sentences.groupby(["doc_id", "lang"]):
        assert g["sent_idx"].tolist() == list(range(len(g))), f"sent_idx not 0..n-1 for {(did, lang)}"
        assert g["line_id"].is_unique
    # the same line_id at the same sent_idx for ar and en
    p = sentences.pivot(index=["doc_id", "sent_idx"], columns="lang", values="line_id")
    assert p["ar"].equals(p["en"]), "line_id differs between aligned ar/en sentences"
    assert sentences.groupby("line_id")["lang"].nunique().eq(2).all(), "every line_id must have ar and en"
    # line_id is derived from doc_id and sent_idx
    exp = sentences["doc_id"] + ":L" + sentences["sent_idx"].map(lambda i: f"{i:05d}")
    assert (sentences["line_id"] == exp).all()


# ----------------------------------------------------------------------------------
# QA content
# ----------------------------------------------------------------------------------
def test_qa_no_duplicates_and_rows(qa):
    assert len(qa) > 0
    assert qa["qa_id"].is_unique
    assert qa["qa_id"].str.startswith("unpc:").all()
    assert (qa["keep"] == True).all()  # noqa: E712
    assert (qa["corpus"] == "unpc").all()
    assert (qa["gold_article"] == "").all()


def test_qa_counts_and_caps(qa):
    assert len(qa) >= 800, f"only {len(qa)} kept questions (target >= 800)"
    assert qa["gold_doc_id"].nunique() >= 250
    per_doc = qa.groupby("gold_doc_id").size()
    assert per_doc.max() <= 6, f"a document has {per_doc.max()} questions"


def test_qa_verify_v2_fields(qa):
    va_ar = qa["verify_answer_ar"].astype(str).str.strip()
    va_en = qa["verify_answer_en"].astype(str).str.strip()
    assert (va_ar != "").all(), "verify_answer_ar must be non-empty for every kept question"
    assert (va_en != "").all(), "verify_answer_en must be non-empty for every kept question"
    assert (qa["faithful_adapt"] == True).all()  # noqa: E712


def test_qa_question_fields(qa):
    for r in qa.itertuples():
        assert isinstance(r.question_ar, str) and r.question_ar.strip()
        assert isinstance(r.question_en, str) and r.question_en.strip()
        assert r.question_lang in ("ar", "en")
        assert r.question_provenance == f"generated_{r.question_lang}"
        assert r.gold_lang == r.question_lang
        assert r.question == (r.question_ar if r.question_lang == "ar" else r.question_en)
        assert r.answer.strip() != ""


def test_qa_gold_docs_exist_in_both_languages(qa, corpus):
    pairs = set(zip(corpus["doc_id"], corpus["lang"]))
    for did in qa["gold_doc_id"].unique():
        assert (did, "ar") in pairs and (did, "en") in pairs, f"{did} missing a language row"
    assert set(qa["gold_doc_id"]) <= set(corpus["doc_id"])


def test_qa_evidence_matches_sentences_and_is_substring_of_doc(qa, sentences, doc_text):
    sent = {(r.doc_id, r.lang, int(r.sent_idx)): (r.line_id, r.text) for r in sentences.itertuples()}
    for r in qa.itertuples():
        for lang, ev_text, sidx in (("ar", r.evidence_text_ar, int(r.evidence_sent_idx_ar)),
                                    ("en", r.evidence_text_en, int(r.evidence_sent_idx_en))):
            key = (r.gold_doc_id, lang, sidx)
            assert key in sent, f"no sentence {key}"
            line_id, text = sent[key]
            assert text == ev_text, f"evidence text differs from sentences.parquet at {key}"
            assert ev_text in doc_text[(r.gold_doc_id, lang)], f"evidence not substring of doc {key}"
            assert r.evidence_line_id == f"{r.gold_doc_id}:L{sidx:05d}"
            assert r.evidence_line_id == line_id
        assert int(r.evidence_sent_idx_ar) == int(r.evidence_sent_idx_en)


def test_qa_split_is_by_document(qa):
    expected = qa["gold_doc_id"].map(
        lambda d: "dev" if int(_sha1("split|" + d)[:8], 16) % 10000 < 2000 else "test")
    assert (qa["split"] == expected).all(), "split does not match sha1(doc_id) rule"
    assert qa.groupby("gold_doc_id")["split"].nunique().max() == 1, "a document is in both splits"
    dev_share = qa.drop_duplicates("gold_doc_id")["split"].eq("dev").mean()
    assert 0.10 <= dev_share <= 0.35, f"dev doc share {dev_share:.2f} far from 20%"


def test_qa_provenance_balance(qa):
    n_ar = int((qa["question_provenance"] == "generated_ar").sum())
    n_en = int((qa["question_provenance"] == "generated_en").sum())
    n = len(qa)
    assert abs(n_ar - n_en) <= 0.05 * n, f"provenance imbalance {n_ar} vs {n_en} of {n}"


# ---- lexical rules (independent re-implementation) ----
_DIAC = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


def _norm_tokens(s: str, lang: str) -> list[str]:
    s = str(s)
    if lang == "ar":
        s = _DIAC.sub("", s)
        for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ٱ", "ا"), ("ى", "ي"),
                     ("ة", "ه"), ("ؤ", "و"), ("ئ", "ي")):
            s = s.replace(a, b)
    s = unicodedata.normalize("NFKC", s).casefold()
    return re.findall(r"[^\W_]+", s)


def _overlap(q: str, ev: str, lang: str) -> float:
    tq, te = _norm_tokens(q, lang), _norm_tokens(ev, lang)
    a = {tuple(tq[i:i + 3]) for i in range(len(tq) - 2)}
    b = {tuple(te[i:i + 3]) for i in range(len(te) - 2)}
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def test_qa_word_count_and_overlap(qa):
    for r in qa.itertuples():
        for lang, q, ev, stored in (("ar", r.question_ar, r.evidence_text_ar, r.overlap_ar),
                                    ("en", r.question_en, r.evidence_text_en, r.overlap_en)):
            wc = len(str(q).split())
            assert 3 <= wc <= 25, f"{r.qa_id} {lang}: {wc} words"
            ov = _overlap(q, ev, lang)
            assert abs(ov - float(stored)) < 1e-3, f"{r.qa_id} {lang}: stored overlap {stored} != {ov}"
            assert ov <= 0.30, f"{r.qa_id} {lang}: overlap {ov:.3f} > 0.30"
        ratio = len(str(r.question_ar).split()) / max(1, len(str(r.question_en).split()))
        assert WORD_RATIO_LO <= ratio <= WORD_RATIO_HI, f"{r.qa_id}: ar/en word ratio {ratio:.2f}"


# ---- v2 script purity / deictic / anchor header rules (independent re-implementation) ----
_AR_PUNCT = set("؟،؛.,:;-/()%\"'")
_AR_LATIN_RUN = re.compile(r"[A-Za-z]+")
_AR_ACRONYM = re.compile(r"[A-Z]{2,8}")


def _ar_letter(ch: str) -> bool:
    o = ord(ch)
    return (0x0621 <= o <= 0x063A or 0x0641 <= o <= 0x064A or 0x066E <= o <= 0x066F
            or 0x0671 <= o <= 0x06D3 or o == 0x06D5 or 0x06FA <= o <= 0x06FF
            or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF)


def _ar_mark(ch: str) -> bool:
    o = ord(ch)
    return (0x0610 <= o <= 0x061A or o == 0x0640 or 0x064B <= o <= 0x065F or o == 0x0670
            or 0x06D6 <= o <= 0x06ED)


def _any_digit(ch: str) -> bool:
    o = ord(ch)
    return ("0" <= ch <= "9") or (0x0660 <= o <= 0x0669) or (0x06F0 <= o <= 0x06F9)


def _script_pure(q: str, lang: str) -> bool:
    q = str(q)
    if not q.strip():
        return False
    if lang == "en":
        has_latin = False
        for c in q:
            if c.isalpha():
                if "LATIN" not in unicodedata.name(c, ""):
                    return False
                has_latin = True
            elif c.isspace():
                continue
            elif 0x20 <= ord(c) <= 0x7E:
                continue
            else:
                return False
        return has_latin
    covered = set()
    for m in _AR_LATIN_RUN.finditer(q):
        a, b = m.start(), m.end()
        before = q[a - 1] if a > 0 else " "
        after = q[b] if b < len(q) else " "
        if ((before.isspace() or before in _AR_PUNCT) and (after.isspace() or after in _AR_PUNCT)
                and _AR_ACRONYM.fullmatch(m.group(0))):
            covered.update(range(a, b))
    has_ar = False
    for i, c in enumerate(q):
        if c.isspace() or _any_digit(c) or c in _AR_PUNCT:
            continue
        if _ar_letter(c):
            has_ar = True
            continue
        if _ar_mark(c) or i in covered:
            continue
        return False
    return has_ar


_EN_DEICTIC = re.compile(
    r"(?i)\b(?:this|that|these|those)\b|\bthe\s+(?:document|report|resolution|study|paper)\b")
_AR_DEICTIC = re.compile(
    r"(?<![\w])(?:وب|ول|فب|فل|[وفبل])?(?:هذا|هذه|هذان|ذلك|تلك)(?![\w])"
    r"|(?<![\w])(?:(?:[وفبك]?ال)|لل)(?:مذكور(?:ة)?|وثيقة|تقرير)(?![\w])")
_EN_HEADER = re.compile(
    r"^(?:held\s+(?:at|in|on)\b|the\s+(?:meeting|session)\s+(?:was\s+|is\s+)?"
    r"(?:called to order|opened|commenced|resumed|adjourned|suspended|held)\b)", re.I)
_AR_HEADER = re.compile(
    r"^(?:افتتح(?:ت)?\s+(?:الجلسة|الاجتماع)|دُ?عي(?:ت)?\s+(?:الجلسة|الاجتماع)\s+إلى\s+النظام|"
    r"عُ?قد(?:ت)?\s+(?:الجلسة|الاجتماع)|معقود(?:ة)?\s+(?:في|بـ)\s|بدأ(?:ت)?\s+(?:الجلسة|الاجتماع))")


def test_qa_script_purity_100pct(qa):
    bad = []
    for r in qa.itertuples():
        if not _script_pure(r.question_ar, "ar"):
            bad.append((r.qa_id, "ar"))
        if not _script_pure(r.question_en, "en"):
            bad.append((r.qa_id, "en"))
    assert not bad, f"script purity must pass 100%; first failures: {bad[:10]}"


def test_qa_no_deictic_questions(qa):
    bad = []
    for r in qa.itertuples():
        if _AR_DEICTIC.search(str(r.question_ar)):
            bad.append((r.qa_id, "ar"))
        if _EN_DEICTIC.search(str(r.question_en)):
            bad.append((r.qa_id, "en"))
    assert not bad, f"deictic wording in kept questions: {bad[:10]}"


def test_qa_evidence_not_bare_header(qa):
    for r in qa.itertuples():
        for lang, ev in (("ar", str(r.evidence_text_ar)), ("en", str(r.evidence_text_en))):
            t = ev.strip()
            assert not (t.endswith(":") or t.endswith("：")), f"{r.qa_id} {lang}: list lead-in evidence"
            if lang == "ar":
                assert not _AR_HEADER.search(t), f"{r.qa_id}: bare Arabic meeting header evidence"
            else:
                assert not _EN_HEADER.search(t), f"{r.qa_id}: bare English meeting header evidence"


def test_qa_answerable_flags(qa):
    assert (qa["answerable_ar"] == True).all()  # noqa: E712
    assert (qa["answerable_en"] == True).all()  # noqa: E712


def test_qa_evidence_not_shared_between_docs(qa, corpus):
    norm = {}
    for r in corpus.itertuples():
        norm[(r.doc_id, r.lang)] = " " + " ".join(_norm_tokens(r.text, r.lang)) + " "
    for r in qa.itertuples():
        for lang, ev in (("ar", r.evidence_text_ar), ("en", r.evidence_text_en)):
            ne = " " + " ".join(_norm_tokens(ev, lang)) + " "
            assert ne.strip(), f"empty normalised evidence {r.qa_id} {lang}"
            for (did, lg), text in norm.items():
                if lg == lang and did != r.gold_doc_id:
                    assert ne not in text, f"evidence of {r.qa_id} ({lang}) also occurs in {did}"


def test_qa_language_id(qa):
    if not LID_MODEL.exists():
        pytest.skip(f"lid model not found at {LID_MODEL}")
    import fasttext
    model = fasttext.load_model(str(LID_MODEL))

    def predict(texts: list[str]):
        labels, probs = model.predict([t.replace("\n", " ") for t in texts], k=1)
        return [(l[0].replace("__label__", ""), float(p[0])) for l, p in zip(labels, probs)]

    n_ok = 0
    n_tot = 0
    for lang, col in (("ar", "question_ar"), ("en", "question_en")):
        for (lab, prob) in predict(qa[col].astype(str).tolist()):
            n_tot += 1
            n_ok += int(lab == lang and prob >= 0.8)
    assert n_ok / n_tot >= 0.98, f"language ID pass rate {n_ok}/{n_tot} < 98%"


def test_models_recorded(qa):
    gen = set(qa["gen_model"].unique())
    ver = set(qa["verify_model"].unique())
    assert len(gen) == 1 and next(iter(gen)).strip() != ""
    assert len(ver) == 1 and next(iter(ver)).strip() != ""
    g, v = next(iter(gen)), next(iter(ver))
    assert (qa["prompt_version"].astype(str) == "v2").all()
    if not ALLOW_STUB:
        assert "stub" not in g.lower(), "qa.parquet was produced by the stub backend"
        assert "stub" not in v.lower(), "qa.parquet was produced by the stub backend"
        assert g == REQUIRED_GEN_MODEL, f"generator must be {REQUIRED_GEN_MODEL}, got {g}"
        assert v == REQUIRED_VERIFY_MODEL, f"verifier must be {REQUIRED_VERIFY_MODEL}, got {v}"
        assert g.lower() != v.lower(), "generator and verifier must be different model families"
        assert "7b" not in g.lower() and "7b" not in v.lower(), "7B fallback models are not allowed in v2"


# ----------------------------------------------------------------------------------
# audit sheet
# ----------------------------------------------------------------------------------
def test_audit_sheet(qa):
    p = DATA / "audit_sheet_unpc_v2.csv"
    raw = p.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "audit sheet must be UTF-8 with BOM"
    sheet = pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    assert list(sheet.columns) == AUDIT_COLS
    assert len(sheet) == 100
    assert sheet["qa_id"].is_unique
    m = qa.set_index("qa_id")
    assert set(sheet["qa_id"]) <= set(m.index), "audit sheet has qa_id not in qa.parquet"
    provs = m.loc[sheet["qa_id"], "question_provenance"].value_counts().to_dict()
    assert provs.get("generated_ar", 0) == 50 and provs.get("generated_en", 0) == 50, provs
    for r in sheet.itertuples(index=False):
        row = m.loc[r.qa_id]
        assert r.question_ar == row["question_ar"]
        assert r.question_en == row["question_en"]
        assert r.evidence_text_ar == row["evidence_text_ar"]
        assert r.evidence_text_en == row["evidence_text_en"]
    for c in HUMAN_COLS:
        assert sheet[c].isna().all() or (sheet[c].astype(str).str.strip() == "").all(), f"{c} must be empty"


# ----------------------------------------------------------------------------------
# report additions
# ----------------------------------------------------------------------------------
def test_questions_per_doc_csv(qa, corpus):
    p = DATA / "questions_per_doc.csv"
    df = pd.read_csv(p)
    assert list(df.columns) == ["doc_id", "doc_seq", "symbol", "year_bin", "family", "doc_type",
                                "n_kept", "generated_ar", "generated_en", "natural", "keyword"]
    docs = set(corpus["doc_id"].unique())
    assert set(df["doc_id"]) == docs, "questions_per_doc.csv must cover every selected document"
    assert df["doc_id"].is_unique
    assert int(df["n_kept"].sum()) == len(qa)
    assert int(df["generated_ar"].sum()) == int((qa["question_provenance"] == "generated_ar").sum())
    assert int(df["generated_en"].sum()) == int((qa["question_provenance"] == "generated_en").sum())
    assert int(df["natural"].sum()) == int((qa["query_style"] == "natural").sum())
    assert int(df["keyword"].sum()) == int((qa["query_style"] == "keyword").sum())
    assert ((df["n_kept"] >= 0) & (df["n_kept"] <= 6)).all()
    by_doc = qa.groupby("gold_doc_id").size()
    exp = df.set_index("doc_id")["n_kept"]
    for did, n in by_doc.items():
        assert int(exp.loc[did]) == int(n), f"n_kept mismatch for {did}"


def test_build_report_has_required_sections():
    txt = (DATA / "build_report.md").read_text(encoding="utf-8")
    for heading in ("### Counts per verification rule", "### Kept questions per document",
                    "### Keyword / natural split", "### Provenance balance",
                    "### Rejection reasons per language", "### JSON parse-failure rate",
                    "### Local filters"):
        assert heading in txt, f"build_report.md missing section: {heading}"
    for stage in ("| fact |", "| generate |", "| adapt |", "| verify_ar |", "| verify_en |",
                  "| same_answer_ar |", "| same_answer_en |", "| presupp_ar |", "| presupp_en |",
                  "| specific_ar |", "| specific_en |", "| fluency |", "| backtrans |", "| faithful |"):
        assert stage in txt, f"parse-failure table missing row {stage}"
    for rule in ("word-count ratio", "script purity", "deictic wording", "(d) Arabic fluency",
                 "(e) adaptation faithfulness", "(b) presupposition", "(c) specificity"):
        assert rule in txt, f"counts-per-rule table missing: {rule}"
    assert "PASS" in txt.split("### Provenance balance", 1)[1].split("###", 1)[0]
