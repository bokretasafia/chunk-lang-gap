"""Merge several scraped_legal jsonl files, keeping the longest text per (law, lang).

Use when the same corpus was scraped from more than one machine.
"""
import argparse
import json
from pathlib import Path


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("inputs", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    best = {}
    for f in a.inputs:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            k = (str(r["law_id"]), r["lang"])
            if k not in best or len(r["text"]) > len(best[k]["text"]):
                best[k] = r

    with open(a.out, "w", encoding="utf-8") as fh:
        for r in best.values():
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"merged {len(best)} (law, lang) rows -> {a.out}")


if __name__ == "__main__":
    main()
