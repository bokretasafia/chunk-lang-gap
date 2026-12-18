"""Merge shard results, choose overlap on dev, test the language x size interaction
with a document-clustered bootstrap."""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["hit1", "hit5", "hit10", "rr", "ndcg10", "cov512", "cov2000"]
LOWER_IS_BETTER = {"tok_first_rel"}


def load_results(results_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(results_dir, "results_*.parquet")))
    if not files:
        raise SystemExit(f"no results_*.parquet in {results_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def select_overlap(dev: pd.DataFrame) -> pd.DataFrame:
    """Pick one overlap per (corpus, model, unit), pooled over languages and query sides,
    so that the interaction contrast never uses language-specific tuning."""
    g = (dev.groupby(["corpus", "model", "unit", "size", "overlap"])["rr"]
            .mean().reset_index())
    best = g.sort_values("rr").groupby(["corpus", "model", "unit", "size"]).tail(1)
    return best[["corpus", "model", "unit", "size", "overlap"]].reset_index(drop=True)


def _bootstrap_group_means(df: pd.DataFrame, value: str, cluster: str, group: str,
                           reps: int = 20000, seed: int = 0, block: int = 250):
    clusters = pd.Categorical(df[cluster])
    codes = clusters.codes
    groups = pd.Categorical(df[group])
    gcodes = groups.codes
    C, G = len(clusters.categories), len(groups.categories)
    sums = np.zeros((C, G))
    cnts = np.zeros((C, G))
    np.add.at(sums, (codes, gcodes), df[value].to_numpy(dtype=np.float64))
    np.add.at(cnts, (codes, gcodes), 1.0)
    rng = np.random.default_rng(seed)
    out = np.empty((reps, G))
    for start in range(0, reps, block):
        n = min(block, reps - start)
        draws = rng.integers(0, C, size=(n, C))
        bs = sums[draws].sum(axis=1)
        bc = cnts[draws].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[start:start + n] = np.where(bc > 0, bs / bc, np.nan)
    return out, list(groups.categories)


def aggregate_metrics(df: pd.DataFrame, overlap_map: pd.DataFrame) -> pd.DataFrame:
    sel = df.merge(overlap_map, on=["corpus", "model", "unit", "size", "overlap"])
    keys = ["corpus", "model", "unit", "doc_lang", "query_lang", "size"]
    out = (sel.groupby(keys)[METRICS].agg(["mean", "count"]))
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    return out.reset_index()


def interaction_table(df: pd.DataFrame, overlap_map: pd.DataFrame, reps: int = 20000) -> pd.DataFrame:
    sel = df.merge(overlap_map, on=["corpus", "model", "unit", "size", "overlap"])
    rows = []
    for (corpus, model, unit, ql), sub in sel.groupby(["corpus", "model", "unit", "query_lang"]):
        sub = sub[sub["doc_lang"].isin(["ar", "en"])]
        if sub.empty:
            continue
        sizes = sorted(sub["size"].unique())
        cell = sub["doc_lang"].astype(str) + "|" + sub["size"].astype(str)
        sub = sub.assign(cell=cell)
        for metric in METRICS:
            means, labels = _bootstrap_group_means(sub, metric, "gold_doc", "cell", reps=reps)
            pos = {lab: i for i, lab in enumerate(labels)}
            point = sub.groupby("cell")[metric].mean().to_dict()
            for a, b in zip(sizes, sizes[1:]):
                ka, kb = f"ar|{a}", f"ar|{b}"
                ea, eb = f"en|{a}", f"en|{b}"
                if not all(k in pos for k in (ka, kb, ea, eb)):
                    continue
                gap_a = point[ka] - point[ea]
                gap_b = point[kb] - point[eb]
                did_b = (means[:, pos[kb]] - means[:, pos[eb]]) - (means[:, pos[ka]] - means[:, pos[ea]])
                did_b = did_b[~np.isnan(did_b)]
                if did_b.size == 0:
                    continue
                lo, hi = np.percentile(did_b, [2.5, 97.5])
                p = min(1.0, 2 * min(((did_b <= 0).sum() + 1) / (len(did_b) + 1), ((did_b >= 0).sum() + 1) / (len(did_b) + 1)))
                rows.append(dict(corpus=corpus, model=model, unit=unit, query_lang=ql,
                                 metric=metric, size_a=a, size_b=b,
                                 gap_a=gap_a, gap_b=gap_b, did=gap_b - gap_a,
                                 ci_lo=lo, ci_hi=hi, p=p, reps=len(did_b)))
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values(["corpus", "model", "unit", "query_lang", "metric", "size_a"])
    return out


def write_summary(path: Path, metrics_tbl: pd.DataFrame, inter: pd.DataFrame,
                  overlap_map: pd.DataFrame, n_rows: int) -> None:
    lines = ["# Chunking x language experiment", "",
             f"- result rows: {n_rows}",
             f"- overlap choices (dev, pooled over languages): "
             f"{len(overlap_map)} (corpus, model, unit, size) cells", ""]
    lines += ["## Overlap selected on dev", "", overlap_map.to_markdown(index=False), ""]
    if not inter.empty:
        sig = inter[inter["p"] < 0.05]
        lines += ["## Language x size interactions (test, p < 0.05)", ""]
        lines += [sig.to_markdown(index=False) if not sig.empty else "_none_", ""]
        lines += ["## All interactions", "", inter.to_markdown(index=False), ""]
    lines += ["## Test metrics", "", metrics_tbl.to_markdown(index=False), ""]
    path.write_text("\n".join(lines))


def plot(df: pd.DataFrame, overlap_map: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sel = df.merge(overlap_map, on=["corpus", "model", "unit", "size", "overlap"])
    tok = sel[(sel["unit"] == "token") & (sel["query_lang"] == sel["doc_lang"]) & (sel["split"] == "test")]
    if tok.empty:
        return
    models = sorted(tok["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 3.6), squeeze=False)
    for ax, m in zip(axes[0], models):
        sub = tok[tok["model"] == m].groupby(["doc_lang", "size"])["rr"].mean().unstack(0)
        for lang in sub.columns:
            ax.plot(sub.index, sub[lang], marker="o", label=lang)
        ax.set_title(f"{m} (monolingual, MRR)")
        ax.set_xlabel("chunk size (tokens)")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--reps", type=int, default=20000)
    a = p.parse_args(argv)
    out_dir = Path(a.out_dir or a.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(a.results_dir)
    dev = df[df["split"] == "dev"]
    test = df[df["split"] == "test"].copy()
    if dev.empty:
        print("WARNING: dev split is empty; selecting overlaps on all rows")
    overlap_map = select_overlap(dev if not dev.empty else df)
    if overlap_map.empty:
        overlap_map = df[["corpus", "model", "unit", "size", "overlap"]].drop_duplicates()
    metrics_tbl = aggregate_metrics(test, overlap_map)
    inter = interaction_table(test, overlap_map, reps=a.reps)

    overlap_map.to_csv(out_dir / "overlap_selection.csv", index=False)
    metrics_tbl.to_csv(out_dir / "metrics_test_selected.csv", index=False)
    inter.to_csv(out_dir / "interaction_test.csv", index=False)
    write_summary(out_dir / "summary.md", metrics_tbl, inter, overlap_map, len(df))
    try:
        plot(df, overlap_map, out_dir / "fig_interaction.png")
    except Exception as exc:  # plotting is best-effort
        print(f"plot skipped: {exc}")
    print(f"wrote {out_dir/'summary.md'}, interaction rows={len(inter)}")


if __name__ == "__main__":
    main()
