"""Freeze a parallel Arabic/English UAE-law corpus from Wayback snapshots.

The live site (uaelegislation.gov.ae) is Imperva-protected and returns 403 to
headless clients, so this uses archived snapshots. Run it on a machine with
internet (not inside the cluster), then stage the frozen parquet on the PVC.
Resumable: every fetched page is cached under --cache.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

HOSTS = ("uaelegislation.gov.ae", "www.uaelegislation.gov.ae")
ART_AR = re.compile(r"المادة\s*[\(\[]?\s*[\d\u0660-\u0669]+")
ART_EN = re.compile(r"Article\s*[\(\[]?\s*\d+")
GOOD_CHARS = 2000   # shorter pages are metadata-only snapshots, not law text
GOOD_ARTS = 3


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) parallel-chunking-research/0.1",
        "Accept-Language": "en-US,en;q=0.9,ar;q=0.8",
    })
    return s


def get(session: requests.Session, url: str, timeout: int = 90):
    for attempt in range(7):
        try:
            r = session.get(url, timeout=timeout)
        except requests.RequestException:
            time.sleep(10 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r
        if r.status_code in (429, 503):
            time.sleep(min(300, 60 * (attempt + 1)))
        else:
            time.sleep(5 * (attempt + 1))
    return None


def snapshots(session, lang: str, law_id: str) -> list[str]:
    for host in HOSTS:
        url = (f"https://web.archive.org/cdx/search/cdx?url={host}/{lang}/legislations/{law_id}"
               f"&output=json&filter=statuscode:200&collapse=digest&limit=-5")
        r = get(session, url)
        if not r:
            continue
        try:
            rows = r.json()
        except ValueError:
            continue
        if len(rows) > 1:
            return [row[1] for row in rows[1:]]
    return []


def score_html(html: str, lang: str) -> tuple[int, int, str, str]:
    title, text = extract_main(html)
    n = len((ART_AR if lang == "ar" else ART_EN).findall(text))
    return n, len(text), title, text


def fetch_html(session, lang: str, law_id: str, cache: Path) -> tuple[str | None, str | None]:
    path = cache / lang / f"{law_id}.html"
    best = None  # (articles, chars, html, url)
    if path.exists() and path.stat().st_size > 20_000:
        html = path.read_text(encoding="utf-8", errors="replace")
        n, c, _, _ = score_html(html, lang)
        if n >= GOOD_ARTS and c >= GOOD_CHARS:
            return html, "cache"
        best = (n, c, html, "cache")  # junk snapshot: look for a better one
    for ts in reversed(snapshots(session, lang, law_id)):
        for host in HOSTS:
            url = f"https://web.archive.org/web/{ts}id_/https://{host}/{lang}/legislations/{law_id}"
            r = get(session, url)
            time.sleep(1.2)
            if r is None or len(r.text) < 20_000:
                continue
            if "Article" not in r.text and "المادة" not in r.text:
                continue
            n, c, _, _ = score_html(r.text, lang)
            if best is None or (n, c) > best[:2]:
                best = (n, c, r.text, url)
                if n >= GOOD_ARTS and c >= GOOD_CHARS:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(r.text, encoding="utf-8")
                    return r.text, url
    if best is None or best[3] == "cache":
        return (best[2], best[3]) if best else (None, None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(best[2], encoding="utf-8")
    return best[2], best[3]


def extract_main(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "lxml")
    title_el = soup.find("h2")
    title = title_el.get_text(" ", strip=True) if title_el else (soup.title.get_text() if soup.title else "")
    for bad in soup(["script", "style", "noscript", "header", "footer", "nav"]):
        bad.decompose()
    main = soup.find("main") or soup.body or soup
    parts: list[str] = []
    for el in main.find_all(["h1", "h2", "h3", "h4", "h5", "p", "li"]):
        t = el.get_text(" ", strip=True)
        if not t:
            continue
        if el.name.startswith("h"):
            parts.append("#### " + t)
        else:
            parts.append(t)
    text = "\n\n".join(parts)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--legal-corpus", required=True, help="released legal_corpus.parquet (law_id list)")
    p.add_argument("--out", required=True, help="output jsonl")
    p.add_argument("--cache", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--sleep", type=float, default=1.5)
    p.add_argument("--only-junk", action="store_true",
                   help="re-fetch only rows already in --out whose snapshot was a "
                        "metadata page (short or no article labels)")
    a = p.parse_args(argv)

    import pyarrow.parquet as pq

    law_ids = sorted(set(pq.read_table(a.legal_corpus, columns=["law_id"]).to_pydict()["law_id"]))
    if a.limit:
        law_ids = law_ids[:a.limit]

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = Path(a.cache)
    done = set()
    junk = set()
    if out.exists():
        last = {}
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                last[(r["law_id"], r["lang"])] = r
            except Exception:
                pass
        done = set(last)
        junk = {k for k, r in last.items()
                if r.get("chars", 0) < GOOD_CHARS or r.get("n_articles", 0) == 0}

    session = make_session()
    stats = {"ok": 0, "miss": 0, "skipped": 0}
    with out.open("a", encoding="utf-8") as fh:
        for i, law_id in enumerate(law_ids):
            for lang in ("en", "ar"):
                key = (law_id, lang)
                if a.only_junk:
                    if key not in junk:
                        continue
                elif key in done:
                    stats["skipped"] += 1
                    continue
                html, src = fetch_html(session, lang, law_id, cache)
                if html is None:
                    stats["miss"] += 1
                    print(f"[{i+1}/{len(law_ids)}] {law_id}/{lang}: MISS", flush=True)
                    continue
                title, text = extract_main(html)
                n_art = len(ART_AR.findall(text)) if lang == "ar" else len(ART_EN.findall(text))
                rec = dict(law_id=law_id, lang=lang, title=title, text=text,
                           n_articles=n_art, chars=len(text), source=src)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                stats["ok"] += 1
                print(f"[{i+1}/{len(law_ids)}] {law_id}/{lang}: {len(text)} chars, "
                      f"{n_art} articles", flush=True)
                time.sleep(a.sleep)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
