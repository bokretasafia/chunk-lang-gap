"""Re-analysis of existing result shards, no re-embedding:

- cross-language DiD (doc_lang ar - en, fixed query language) on a fixed 0% overlap grid
  versus the dev-selected overlap grid;
- same-language contrast (ar query->ar docs vs en query->en docs) with the same DiD;
- Holm correction per family;
- gap-vs-chunk-size figures with cluster-bootstrap CIs.

Run on the pod from $HOME:
  python ~/chunk-lang-gap/scripts/reanalyze.py --results-dir ~/results --out-dir ~/results/reanalysis
"""
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["hit1", "hit5", "hit10", "rr", "ndcg10", "cov512", "cov2000"]
PRIMARY = ("hit1", "hit5", "rr")


def load_results(results_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(results_dir, "results_*.parquet")))
    if not files:
        raise SystemExit(f"no results_*.parquet in {results_dir}")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def bootstrap_group_means(df, value, cluster="gold_doc", group="cell",
                          reps=2000, seed=0, block=250):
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


def cross_language_did(sub: pd.DataFrame, reps: int) -> pd.DataFrame:
    rows = []
    for (model, unit, ql), s in sub.groupby(["model", "unit", "query_lang"]):
        sizes = sorted(s["size"].unique())
        s = s.assign(cell=s["doc_lang"].astype(str) + "|" + s["size"].astype(str))
        for metric in METRICS:
            means, labels = bootstrap_group_means(s, metric, reps=reps)
            pos = {lab: i for i, lab in enumerate(labels)}
            point = s.groupby("cell")[metric].mean().to_dict()
            for a, b in zip(sizes, sizes[1:]):
                keys = [f"ar|{a}", f"ar|{b}", f"en|{a}", f"en|{b}"]
                if not all(k in pos for k in keys):
                    continue
                did_b = ((means[:, pos[f"ar|{b}"]] - means[:, pos[f"en|{b}"]])
                         - (means[:, pos[f"ar|{a}"]] - means[:, pos[f"en|{a}"]]))
                did_b = did_b[~np.isnan(did_b)]
                if did_b.size == 0:
                    continue
                lo, hi = np.percentile(did_b, [2.5, 97.5])
                rows.append(dict(
                    kind="cross_language", model=model, unit=unit, query_lang=ql,
                    metric=metric, size_a=a, size_b=b,
                    gap_a=point[f"ar|{a}"] - point[f"en|{a}"],
                    gap_b=point[f"ar|{b}"] - point[f"en|{b}"],
                    did=did_b.mean(), ci_lo=lo, ci_hi=hi,
                    p=min(1.0, 2 * min(((did_b <= 0).sum() + 1) / (len(did_b) + 1), ((did_b >= 0).sum() + 1) / (len(did_b) + 1))),
                    reps=len(did_b)))
    return pd.DataFrame(rows)


def same_language_did(sub: pd.DataFrame, reps: int) -> pd.DataFrame:
    s = sub[sub["doc_lang"] == sub["query_lang"]].copy()
    rows = []
    for (model, unit), g in s.groupby(["model", "unit"]):
        sizes = sorted(g["size"].unique())
        g = g.assign(cell=g["doc_lang"].astype(str) + "|" + g["size"].astype(str))
        for metric in METRICS:
            means, labels = bootstrap_group_means(g, metric, reps=reps)
            pos = {lab: i for i, lab in enumerate(labels)}
            point = g.groupby("cell")[metric].mean().to_dict()
            for a, b in zip(sizes, sizes[1:]):
                keys = [f"ar|{a}", f"ar|{b}", f"en|{a}", f"en|{b}"]
                if not all(k in pos for k in keys):
                    continue
                did_b = ((means[:, pos[f"ar|{b}"]] - means[:, pos[f"en|{b}"]])
                         - (means[:, pos[f"ar|{a}"]] - means[:, pos[f"en|{a}"]]))
                did_b = did_b[~np.isnan(did_b)]
                if did_b.size == 0:
                    continue
                lo, hi = np.percentile(did_b, [2.5, 97.5])
                rows.append(dict(
                    kind="same_language", model=model, unit=unit, query_lang="same",
                    metric=metric, size_a=a, size_b=b,
                    gap_a=point[f"ar|{a}"] - point[f"en|{a}"],
                    gap_b=point[f"ar|{b}"] - point[f"en|{b}"],
                    did=did_b.mean(), ci_lo=lo, ci_hi=hi,
                    p=min(1.0, 2 * min(((did_b <= 0).sum() + 1) / (len(did_b) + 1), ((did_b >= 0).sum() + 1) / (len(did_b) + 1))),
                    reps=len(did_b)))
    return pd.DataFrame(rows)


def holm(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(np.argsort(p), start=1):
        running = max(running, (m - rank + 1) * p[i])
        adj[i] = min(1.0, running)
    return adj


def with_holm(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    df = df.copy()
    df["grid"] = mode
    df["p_holm_all"] = np.nan
    df["p_holm_primary"] = np.nan
    for kind in df["kind"].unique():
        fam = df[df.kind == kind]
        df.loc[fam.index, "p_holm_all"] = holm(fam["p"].to_numpy())
        fam = fam[fam.metric.isin(PRIMARY)]
        if not fam.empty:
            df.loc[fam.index, "p_holm_primary"] = holm(fam["p"].to_numpy())
    return df


def apply_overlap(df: pd.DataFrame, results_dir: str, mode: str):
    if mode == "fixed0":
        return df[df["overlap"] == 0.0]
    sel_path = Path(results_dir) / "overlap_selection.csv"
    if not sel_path.exists():
        print(f"[selected] {sel_path} missing; falling back to fixed0")
        return df[df["overlap"] == 0.0]
    sel = pd.read_csv(sel_path)
    return df.merge(sel, on=["model", "unit", "size", "overlap"])


def gap_figure(test: pd.DataFrame, mode: str, unit: str, metric: str,
               reps: int, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return
    sub = test[test["unit"] == unit]
    models = sorted(sub["model"].unique())
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 3.6), squeeze=False)
    for ax, model in zip(axes[0], models):
        for ql, color in (("ar", "#1f77b4"), ("en", "#d62728")):
            xs, ys, lo, hi = [], [], [], []
            for size in sorted(sub["size"].unique()):
                s = sub[(sub.model == model) & (sub.query_lang == ql) & (sub["size"] == size)]
                if s.empty:
                    continue
                s = s.assign(cell=s["doc_lang"].astype(str))
                means, labels = bootstrap_group_means(s, metric, reps=reps)
                pos = {lab: i for i, lab in enumerate(labels)}
                if "ar" not in pos or "en" not in pos:
                    continue
                gap = means[:, pos["ar"]] - means[:, pos["en"]]
                gap = gap[~np.isnan(gap)]
                xs.append(size)
                ys.append(gap.mean())
                l, h = np.percentile(gap, [2.5, 97.5])
                lo.append(gap.mean() - l)
                hi.append(h - gap.mean())
            if xs:
                ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", capsize=3,
                            label=f"query {ql}", color=color)
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_title(f"{model}: ar-doc minus en-doc, {unit} ({metric})")
        ax.set_xlabel(f"{unit} size")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"wrote {out}")


def _table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def summary_md(rows: pd.DataFrame, out: Path) -> str:
    lines = ["# Re-analysis of existing shards (test split)", ""]
    lines += [f"- interaction rows: {len(rows)}", ""]
    for kind, title in [("cross_language", "Cross-language DiD (ar docs - en docs)"),
                        ("same_language", "Same-language contrast (ar/ar - en/en)")]:
        k = rows[rows.kind == kind]
        lines += [f"## {title}", "",
                  "| grid | family | tests | p<.05 | Holm p<.05 |",
                  "|---|---|---|---|---|"]
        for grid in sorted(k["grid"].unique()):
            for fam in ("all", "primary"):
                m = k[(k["grid"] == grid) & (k.metric.isin(PRIMARY) if fam == "primary" else k.metric.notna())]
                if m.empty:
                    continue
                col = "p_holm_all" if fam == "all" else "p_holm_primary"
                m = m[m[col].notna()]
                lines.append(f"| {grid} | {fam} | {len(m)} | "
                             f"{int((m.p < .05).sum())} | {int((m[col] < .05).sum())} |")
        lines.append("")
    top = (rows[(rows.kind == "cross_language") & (rows["grid"] == "selected") & (rows.p_holm_primary < .05)]
           .sort_values("p_holm_primary").head(20))
    if not top.empty:
        cols = ["model", "unit", "query_lang", "metric", "size_a", "size_b",
                "gap_a", "gap_b", "did", "ci_lo", "ci_hi", "p",
                "p_holm_all", "p_holm_primary"]
        lines += ["## Top Holm-significant cross-language effects (selected grid)", "",
                  _table(top[cols].round(4)), ""]
    same = rows[(rows.kind == "same_language") & (rows["grid"] == "selected") & (rows.p < .05)]
    if not same.empty:
        cols = ["model", "unit", "metric", "size_a", "size_b",
                "gap_a", "gap_b", "did", "ci_lo", "ci_hi", "p",
                "p_holm_all", "p_holm_primary"]
        lines += ["## Same-language interactions (selected grid, raw p<.05)", "",
                  _table(same[cols].round(4).sort_values(["model", "unit", "metric"])), ""]
    text = "\n".join(lines)
    out.write_text(text)
    print(text)
    return text


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=str(Path.home() / "results"))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--reps", type=int, default=20000)
    p.add_argument("--plot-metric", default="hit5")
    a = p.parse_args(argv)
    out_dir = Path(a.out_dir or Path(a.results_dir) / "reanalysis")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(a.results_dir)
    test = df[df["split"] == "test"].copy()
    print(f"loaded rows={len(df)} test={len(test)}")
    if test.empty:
        raise SystemExit("no test rows")

    rows = []
    for mode in ("selected", "fixed0"):
        sub = apply_overlap(test, a.results_dir, mode)
        if sub.empty:
            print(f"[{mode}] no rows"); continue
        c = cross_language_did(sub, a.reps)
        s = same_language_did(sub, a.reps)
        rows.append(with_holm(pd.concat([c, s], ignore_index=True), mode))
    rows = pd.concat(rows, ignore_index=True)
    rows.to_csv(out_dir / "reanalysis_did.csv", index=False)
    summary_md(rows, out_dir / "reanalysis_summary.md")
    for unit in ("token", "char"):
        sel = apply_overlap(test, a.results_dir, "selected")
        gap_figure(sel, "selected", unit, a.plot_metric, min(a.reps, 1000),
                   out_dir / f"fig_gap_{unit}.png")
    print(f"done: {out_dir}")


if __name__ == "__main__":
    main()
