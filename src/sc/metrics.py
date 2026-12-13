"""Per-query retrieval metrics, including equal-token-budget coverage."""
from __future__ import annotations

import numpy as np


def query_metrics(doc_ids, n_tokens, art_ids, scores, idxs,
                  gold_doc: str, gold_art: str | None = None,
                  budgets=(512, 2000), ks=(1, 5, 10, 20), auc_window: int = 50) -> dict:
    idxs = np.asarray(idxs)
    doc_ids = np.asarray(doc_ids, dtype=object)
    n_tokens = np.asarray(n_tokens)

    rel = doc_ids[idxs] == gold_doc
    first = int(np.argmax(rel)) if rel.any() else -1

    out: dict[str, float | int] = {}
    for k in ks:
        out[f"hit{k}"] = int(bool(rel[:k].any()))
    out["rr"] = 0.0 if first < 0 else 1.0 / (first + 1)
    r10 = rel[:10].astype(np.float64)
    out["ndcg10"] = float(np.sum(r10 / np.log2(np.arange(2, 2 + len(r10)))))

    cum = np.cumsum(n_tokens[idxs])
    for b in budgets:
        out[f"cov{b}"] = int(first >= 0 and cum[first] <= b)
    out["tok_first_rel"] = int(cum[first]) if first >= 0 else -1

    if gold_art is not None:
        arts = np.asarray(art_ids, dtype=object)
        rel_a = rel & (arts[idxs] == gold_art)
        first_a = int(np.argmax(rel_a)) if rel_a.any() else -1
        out["art_hit1"] = int(bool(rel_a[:1].any()))
        out["art_rr"] = 0.0 if first_a < 0 else 1.0 / (first_a + 1)
        out["art_cov2000"] = int(first_a >= 0 and cum[first_a] <= 2000)

    return out
