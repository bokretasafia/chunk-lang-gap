# Chunking x language: does the Arabic/English retrieval gap depend on how text is cut?

A paired study on **parallel** Arabic/English legal documents. Same documents, same
questions in both languages, with chunk size measured in tokens, characters and
whole articles.

Question: on identical content, does the best chunk size differ between Arabic and
English, and does the retrieval gap change when chunks hold the same content instead
of the same number of tokens?

Built to extend Amiraz et al. (ArabicNLP 2025, `chenamiraz/cross-lingual-cost`).

## Design

| factor | levels |
|---|---|
| corpus | legal (travel supported once URLs are mapped) |
| index language | ar, en |
| query language | ar, en (all four cells, incl. cross-lingual) |
| model | `intfloat/multilingual-e5-large` (query:/passage: prefixes), `BAAI/bge-m3` |
| chunk unit | token, char, article/section |
| size | 64 / 128 / 256 / 448 tokens; 240 / 480 / 960 / 1600 chars; article cap 448 |
| overlap | 0 %, 20 % (chosen on dev only, pooled over languages) |

Metrics per query: Hit@1/5/10, MRR, nDCG@10, **equal-token-budget coverage**
(gold doc reached within 512 and 2000 returned tokens), tokens-to-first-relevant.
Article-level metrics are computed only when the query language equals the index
language, because article labels are not aligned across translations.

Analysis: overlap is selected on a hashed 20 % dev split. The reported contrast is
the **language x size interaction** on the held-out split:
`DiD = [MRR_ar(s2) - MRR_ar(s1)] - [MRR_en(s2) - MRR_en(s1)]`,
with a 2,000-rep paired bootstrap clustered by gold document (2.5/97.5 percentiles).
Selecting overlaps pooled across languages avoids per-language tuning bias.

## Data

- Documents: `uaelegislation.gov.ae`, scraped from Wayback snapshots (the live site
  is Imperva-protected). Each law is fetched in both languages; only laws with both
  versions are kept (~250 of 390).
- Validation: scraped text agrees with the released corpus at token Jaccard ~0.98,
  and article counts match across languages.
- Questions: released Amiraz benchmark. The release has **no document ids** and its
  answers are paraphrased (~1 % verbatim), so gold documents are re-assigned with
  **LaBSE** (a model that is not evaluated here), restricted to the released
  supporting language, windows of 256 tokens, top-1 with a margin threshold.
  Ambiguous items are dropped; `label_audit.csv` is exported for human review.
- The missing-language question is produced by NLLB-200 distilled; ~100 items are
  checked by a native speaker.
- Parallel coverage: the release holds each law in exactly one language, so a pair
  needs only the *other* language scraped. `build_corpus` prefers the released text
  for its language, fills it in when the scrape missed it, and keeps the pair only
  if both sides have >= 2000 chars and their unique article-label counts agree
  within 25 % (page snapshots that are metadata-only otherwise slip through).
  Provenance is recorded per document in `source` (`scraped` / `released`). Where a
  released-language document was scraped, it agrees with the released text at
  ~0.95-0.99 token Jaccard.

Known limitations: gold labels are inferred, not given; article labels are
per-language; every pair mixes one released doc with one scraped doc (`source`
column; agreement >=0.95 limits the confound); the legal question set usable for a
paired test is in the hundreds, near the 800 pairs needed for a 5-point effect;
travel has no doc-id to URL mapping yet.

## Layout

```
src/sc/            chunkers, encoders, index, metrics, shard runner, aggregation
src/sc/data/       scrape_legal, build_corpus, label_gold, translate_qa
pipeline/          KFP v2 DAG (optional; used if the KFP API is available)
scripts/           run_shards.sh (Kubernetes Jobs runner), merge_scraped.py, local_smoke.py, probe_cluster.sh
```

Default runner is `scripts/run_shards.sh`: four GPU Jobs (one per doc language and
model) plus an aggregate Job, pinned to the node that holds the RWO workspace PVC.
The KFP DAG in `pipeline/` is equivalent and stays available.

Pipeline DAG: `check_inputs` -> 4 GPU shards (`SC_CORPORA` x ar/en x 2 models) ->
`aggregate`. Shards write one parquet each under `out_root`; aggregate writes
`metrics_test_selected.csv`, `interaction_test.csv`, `summary.md`, `fig_interaction.png`.

## Quick start (no GPU, no model download)

```bash
pip install pandas numpy pyarrow tabulate
python scripts/local_smoke.py     # 20 real laws per language, stub encoder, full chain
```

Expected tail: `smoke OK`, plus `interaction rows=14`.

## Environment

Notebook / CPU side: `pandas pyarrow requests beautifulsoup4 lxml tabulate kfp kfp-kubernetes`
GPU side: the container image (see `Dockerfile`), or the public CUDA image plus
runtime `pip install` (the pipeline does this by default).

Pipeline knobs (set at compile time):

| var | default | meaning |
|---|---|---|
| `SC_CORPORA` | `legal` | comma list of corpora to build shards for |
| `SC_PVC` | empty | PVC claim to mount; empty = code/data baked into the image |
| `SC_MOUNT` | `/mnt/sc` | mount path used by `repo_root`/`data_root`/`out_root` |
| `SC_IMAGE` | `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` | task image |
| `SC_SHARD_SERIAL` | `1` | run shards one at a time (required for RWO claims) |
| `SC_NODE` | empty | pin every task to this node (RWO: the node holding the volume) |

See `RUNBOOK.md` for the end-to-end procedure.
