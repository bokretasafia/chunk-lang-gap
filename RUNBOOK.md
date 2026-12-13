# Runbook

Environment (verified on the notebook `chunk-lang-gap-0`):

```
node          worker4                     H100 NVL (MIG 3g.47gb), nvidia.com/gpu: 1
workspace     /home/jovyan = /dev/rbd0    PVC chunk-lang-gap-workspace, RWO, 60Gi
egress        PyPI OK, Docker Hub OK      runtime pip install works in pods
KFP           API down (503 no healthy upstream; services in safia-bokreta have
              no endpoints) -> run shards as plain Kubernetes Jobs
```

`/home/jovyan` is the volume, so everything under `~` is visible to pods at
`/mnt/sc`. Layout:

```
~/chunk-lang-gap/     code (git clone; PYTHONPATH=~/chunk-lang-gap/src)
~/data/frozen/        corpus.parquet, qa.parquet     -> /mnt/sc/data/frozen
~/raw/                scrape output + released seeds
~/results/            shard output                   -> /mnt/sc/results
~/hf/                 HF cache (HF_HOME)             -> /mnt/sc/hf
```

The volume is RWO and already attached to `worker4`: every pod must be pinned
there, one at a time. `scripts/run_shards.sh` does that for you.

Total wall time: ~1-3 h scrape, ~10 min labeling, ~10 min translation,
~5 min probe, ~6-12 h for the 4 GPU shards (sequential).

---

## 1. Notebook deps

```bash
cd ~/chunk-lang-gap
pip install --user "numpy>=2.2,<2.3" "pandas==2.2.3" "pyarrow==17.0.0"
pip install "sentence-transformers>=3.2" transformers beautifulsoup4 lxml tabulate
```

Torch is in the image; transformers is not. No FAISS in the notebook.

Known-good resolved stack (user site shadows the conda copies): numpy 2.2.6,
pandas 2.2.3, pyarrow 17.0.0, Python 3.11. The image's conda pandas 2.2.3 is
built against NumPy 2 headers and fails on any `to_pandas()`/`Index` call under
the image's numpy 1.26.4 (`TypeError: Cannot convert numpy.ndarray to
numpy.ndarray`); the user-site NumPy 2.2 fixes it, and torch 2.5.1, scipy,
sklearn and pyarrow 17 all work on it. Do not mix the conda numpy back in.

## 2. Freeze the corpus (your step)

The scraper never touches the live site (403, Imperva). It pulls `id_` raw
snapshots from Wayback, sleeps 1.5 s between requests, and is resumable.

```bash
cd ~
mkdir -p data/frozen raw/cache results hf
cp chunk-lang-gap/data_seed/legal_corpus.parquet raw/
cp chunk-lang-gap/data_seed/legal_benchmark.parquet raw/

export PYTHONPATH=~/chunk-lang-gap/src
nohup python -m sc.data.scrape_legal \
  --legal-corpus raw/legal_corpus.parquet \
  --out raw/scraped_legal.jsonl \
  --cache raw/cache \
  --sleep 1.5 > raw/scrape.log 2>&1 &

tail -f raw/scrape.log
```

390 laws x 2 languages, ~4-6 s each -> **50-100 min**, some 429 retries expected.
On repeated `Temporarily Offline`, re-run the same command later (cached laws are
skipped) or use `--sleep 3`.

Progress check:

```bash
python - <<'PY'
import json, collections
c = collections.Counter()
for line in open("raw/scraped_legal.jsonl", encoding="utf-8"):
    c[json.loads(line)["lang"]] += 1
print(dict(c))
PY
```

Gate: both languages in the hundreds (some laws exist in one language only).
A large ar/en imbalance means retries are still missing — rerun the scraper.

Build the frozen parallel corpus:

```bash
python -m sc.data.build_corpus \
  --released raw/legal_corpus.parquet \
  --scraped raw/scraped_legal.jsonl \
  --out data/frozen/corpus.parquet
```

The release already holds one language per law, so a law only needs its *other*
language scraped; `build_corpus` prefers the released text for its language and
keeps a pair only if both sides have >= 2000 chars and article-label counts agree
within 25 %. It prints `parallel laws: N`, `languages filled from released corpus`,
`docs by source`, `pairs dropped (...)`, and writes
`data/frozen/extraction_check.csv` (Jaccard over documents whose released language
was scraped).

Some Wayback snapshots are metadata-only pages (`chars` < 2000 or zero article
labels). Re-fetch those, letting the scraper score every snapshot for the same URL
instead of taking the first one — resumable, appends corrected rows:

```bash
python -m sc.data.scrape_legal --legal-corpus raw/legal_corpus.parquet \
  --out raw/scraped_legal.jsonl --cache raw/cache --sleep 1.5 --only-junk
```

Scraped from two machines (e.g. a copy of `scraped_legal.jsonl` from my run got
staged here) — merge first, longer text wins:

```bash
python scripts/merge_scraped.py raw/scraped_legal.jsonl raw/scraped_local.jsonl \
  --out raw/scraped_merged.jsonl
python -m sc.data.build_corpus --released raw/legal_corpus.parquet \
  --scraped raw/scraped_merged.jsonl --out data/frozen/corpus.parquet
```

```bash
python - <<'PY'
import pandas as pd
print(pd.read_csv("data/frozen/extraction_check.csv").describe())
PY
```

Gate: `parallel laws` >= 160 of 390 (the current scrape yields 163; the junk
re-fetch moves it up); median token Jaccard >= 0.90 on the scraped-vs-released rows
(spot checks gave 0.95-0.98; lower means the HTML extractor grabbed the wrong
block — send me the CSV). Below ~150 pairs the paired test loses power.

## 3. Gold labels + audit (GPU, ~10 min)

```bash
python -m sc.data.label_gold \
  --corpus data/frozen/corpus.parquet \
  --released raw/legal_corpus.parquet \
  --benchmark raw/legal_benchmark.parquet \
  --out data/frozen/qa.parquet \
  --device cuda
```

Downloads LaBSE (~1.8 GB) into `~/hf`. Rank candidates over **all 390 released
laws** (`--released`), then keep an item only if its top-1 law is in the paired
corpus — otherwise a benchmark item whose law never got paired can be "matched"
to some wrong published law and poison the gold set. Prints the share with a
paired top-1, kept/dropped counts.

```bash
python - <<'PY'
import pandas as pd
q = pd.read_parquet("data/frozen/gold_legal.parquet")
k = q[q.keep]
print("kept:", len(k))
print(k.groupby(["corpus", "question_lang"]).size())
print("gold lang:", k["gold_lang"].value_counts().to_dict())
PY
```

Gate: `top-1 law in paired set` >= 40 % (coverage ceiling is ~48 %: 188 of 390
laws paired), kept >= 500 items overall, both `question_lang` values present, both
`gold_lang` values present. Kept < 500 -> rerun with `--min-score 0.25 --min-margin 0.03`.

Audit 150 inferred gold documents (the defense for LaBSE labeling):

```bash
python scripts/make_audit.py \
  --qa data/frozen/gold_legal.parquet \
  --corpus data/frozen/corpus.parquet \
  --out data/frozen/audit --n 150
```

Open `data/frozen/audit.html` in the JupyterLab file browser (worst lexical
overlap first; red = overlap < 0.3, paraphrase is fine, judge semantics). Mark
`verdict` 1/0 per row in `data/frozen/audit.csv` and record the error rate in
`results/label_audit_notes.md`. Above ~15 % errors: tighten to
`--min-score 0.35 --min-margin 0.07` and rerun both label_gold and the audit.

## 4. Translate the missing question (~10 min)

```bash
python -m sc.data.translate_qa \
  --qa data/frozen/gold_legal.parquet \
  --out data/frozen/qa.parquet \
  --device cpu
```

Use `--device cuda` when the MIG slice is free. NLLB-200 distilled (~2.4 GB, into
`~/hf`). Gate: `bilingual fill rate` = `100.0%`. Cached in
`data/frozen/qa.cache.jsonl`, so re-runs are free.

```bash
python - <<'PY'
import pandas as pd
q = pd.read_parquet("data/frozen/qa.parquet")
q.sample(min(100, len(q)), random_state=0)[
    ["qa_id", "question_ar", "question_en"]].to_csv("raw/translation_audit_100.csv", index=False)
PY
```

Have an Arabic speaker score those 100 (adequate / meaning changed / dialect
artifact) and keep the notes in `results/`.

## 5. Probe one shard (~5 min, runs locally in the notebook)

```bash
python -m sc.evalrun \
  --corpus-parquet data/frozen/corpus.parquet \
  --qa-parquet data/frozen/qa.parquet \
  --out-dir results/probe \
  --corpus legal --doc-lang en --model e5-large \
  --units token --token-sizes 64 --overlaps 0 \
  --device cuda --max-queries 20
```

Gate: `results/probe/results_legal_en_e5-large.parquet` has 20 rows per query
language. Full shard = 24 configs; expect 1-3 h per shard on the MIG slice.

## 6. Run the shards (plain Kubernetes Jobs)

KFP is not usable right now (backend 503). `scripts/run_shards.sh` submits four GPU
Jobs (legal x {en, ar} x {e5-large, bge-m3}) then a CPU aggregate Job, all pinned to
`worker4`, mounting the workspace at `/mnt/sc`, waiting for each to finish.

**But** the namespace quota `kf-resource-quota` allows only 1 GPU and the notebook
pod itself holds it, so GPU Jobs fail with `exceeded quota ... requests.nvidia.com/gpu`.
Run the shards inside the notebook instead (it already owns the device; completed
shards are skipped on re-run):

```bash
nohup bash scripts/run_local.sh > results/shards_local.log 2>&1 &
tail -f results/shards_local.log
```


Preview the manifests first (5 docs: 4 shards + aggregate):

```bash
cd ~/chunk-lang-gap
DRY=1 bash scripts/run_shards.sh | head -40
```

Run it detached (the script waits for each job, up to 13 h):

```bash
nohup bash scripts/run_shards.sh > results/shards.log 2>&1 &
tail -f results/shards.log
```

Defaults already match this environment; override only if something moves:

```bash
SC_NODE=worker4 SC_PVC=chunk-lang-gap-workspace \
SC_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime \
bash scripts/run_shards.sh
```

Monitor from a second shell:

```bash
kubectl -n safia-bokreta get jobs
kubectl -n safia-bokreta logs -l app=sc-shard --tail=30 --prefix
```

Each job pip-installs sentence-transformers/faiss-gpu-cu12 (~2 min) and downloads
E5/BGE into `/mnt/sc/hf` on first use (~5 GB, reused by later jobs). If one job
fails, the script stops and prints its last 80 log lines; fix and rerun — completed
shards' parquets are already in `~/results`.

If the KFP API comes back and you prefer the DAG: `pipeline/pipeline.py` still
compiles; use `SC_PVC=chunk-lang-gap-workspace SC_NODE=worker4` and pass
`repo_root=/mnt/sc/chunk-lang-gap`.

## 7. Collect results

```bash
ls ~/results/
cat ~/results/summary.md
```

- `metrics_test_selected.csv` — per-cell test metrics, both query languages.
- `interaction_test.csv` — DiD rows: corpus, unit, model, query lang, size pair,
  estimate, CI, p. Rows whose CI excludes 0 are sizes where the ar/en gap moves
  differently between languages. Cross-lingual cells separate "question language"
  from "passage language"; `cov512`/`cov2000` test whether gaps survive equal
  token budgets.
- `fig_interaction.png` — gap vs size per unit.

Keep with the results: `raw/label_audit_150.csv`, `raw/translation_audit_100.csv`,
`data/frozen/extraction_check.csv`, frozen `corpus.parquet`/`qa.parquet`.

## 8. Troubleshooting

| symptom | cause / fix |
|---|---|
| scraper: `Temporarily Offline` / 429 | Wayback throttling: rerun (resumable), `--sleep 3`, wait an hour |
| live site 403 | Imperva; Wayback only |
| `parallel laws` low | missing snapshots in one language; rerun scraper, check `raw/scrape.log` |
| label_gold OOM | `--window-tokens 192` |
| translate fill rate < 100 % | rerun (cache); else send me the missing `qa_id`s |
| job `Pending` | node pinned but the GPU is busy with the notebook's own claim; wait or stop idle kernels |
| event `Multi-Attach` | pod not on `worker4`; re-apply with the script (it sets nodeSelector) |
| pod rejected: `must specify limits.cpu` | quota wants explicit requests; the script already sets both — check you did not edit the manifest |
| pip timeouts in pod | was OK at setup; retry the job, else build `Dockerfile` and set `SC_IMAGE` |
| `ImagePullBackOff` | Hub was reachable; retry, or use `ghcr.io/...jupyter-pytorch-cuda-full:v1.10.0` (already cached on worker4) |
| aggregate: `WARNING: dev split empty` | too few QAs to hash a dev split; overlap selection is then not held out — check `qa.parquet` size |
| E5/BGE download fails | pre-download with `huggingface-cli download` into `~/hf` |
