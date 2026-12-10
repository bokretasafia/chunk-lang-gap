# Runbook

You run the scraper and the notebook steps; the KFP pipeline does the GPU grid.
Everything below assumes your working dir is `~/sar-gnn-workspace` (the
`sar-gnn-workspace` PVC, 30 Gi, Bound) and that this directory is the **root of the
PVC** — step 0 verifies that, and the pipeline relies on it.

Total wall time: ~1-3 h scrape, ~10 min labeling, ~10 min translation,
~5 min probe, ~6-12 h for the GPU grid (4 shards, serial).

---

## 0. Config I still need from you

Run these on the notebook and paste the output (4 short commands):

```bash
# a) is ~/sar-gnn-workspace itself the PVC root?
findmnt -T ~/sar-gnn-workspace -o TARGET,SOURCE,FSTYPE

# b) how do you reach KFP? (host url or env)
env | grep -iE 'kfp|ml-pipeline|kubeflow'
python -c "import kfp,os; print(kfp.__version__); print({k:os.environ.get(k) for k in ('KF_PIPELINES_UI_ENDPOINT','KFP_HOST','ML_PIPELINE_HOST')})"

# c) GPU resource key + image your GPU pods already use
kubectl get pods -n safia-bokreta -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.spec.containers[0].image}{"\n"}{end}' | head

# d) can pods reach PyPI and Docker Hub? one-off test pod
kubectl run nettest -n safia-bokreta --rm -it --restart=Never --image=busybox:1.36 \
  -- sh -c 'wget -qO- https://pypi.org/simple/ >/dev/null && echo PYPI_OK; wget -qO- https://registry-1.docker.io/v2/ >/dev/null && echo HUB_OK || echo HUB_BLOCKED'
```

What each answer decides:

| answer | used as |
|---|---|
| (a) source is a ceph/rbd device | `$PWD` = PVC root; `repo_root=/mnt/sc/repo` works |
| (a) source is overlay/`/` | files are **not** on the PVC; move them under the mount first |
| (b) host URL | `kfp.Client(host=...)`, or upload `pipeline.yaml` in the UI |
| (c) different image | set `SC_IMAGE` to that image (it must have CUDA + Python 3.10+) |
| (c) different GPU key | edit `_gpu()` in `pipeline/pipeline.py` (`nvidia.com/gpu` assumed) |
| (d) `HUB_BLOCKED` or no `PYPI_OK` | build `Dockerfile`, push to your registry, `SC_IMAGE=<that>` |

If (a) fails, stop and tell me the mount path — the layout below must sit on the
PVC or pod tasks won't see the data.

---

## 1. Lay out the workspace

From Windows, copy the bundle (it already contains the released parquets under
`data_seed/`):

```bash
scp dist/sc_bundle.tar.gz <user>@<notebook>:~/sar-gnn-workspace/
```

On the notebook:

```bash
cd ~/sar-gnn-workspace
mkdir -p repo data/frozen raw raw/cache hf results
tar xzf sc_bundle.tar.gz -C repo
export PYTHONPATH=$PWD/repo/src
```

Final layout (this is what the KFP pods mount at `/mnt/sc`):

```
repo/            code (src, pipeline, scripts, README, RUNBOOK)
data/frozen/     corpus.parquet, qa.parquet        <- produced below
raw/             scrape output + released seeds
hf/              HF cache (HF_HOME)
results/         pipeline output
```

Sanity check that it is really on the PVC: `df -h .` should show the 30 Gi volume.

## 2. Notebook deps

KFP 2.11.0 and `kfp-kubernetes` are already there per our earlier check. Add the rest:

```bash
pip install "sentence-transformers>=3.2" transformers beautifulsoup4 lxml tabulate pyarrow pandas
```

Torch is already in the notebook image. Do **not** install `faiss-gpu` here; only the
GPU pods need FAISS.

## 3. Freeze the corpus (this is your step)

The scraper never touches the live site (403, Imperva). It pulls `id_` raw snapshots
from Wayback, `--sleep 1.5` between requests, and is resumable (JSONL + HTML cache).

```bash
cd ~/sar-gnn-workspace
cp repo/data_seed/legal_corpus.parquet raw/
cp repo/data_seed/legal_benchmark.parquet raw/

nohup python -m sc.data.scrape_legal \
  --legal-corpus raw/legal_corpus.parquet \
  --out raw/scraped_legal.jsonl \
  --cache raw/cache \
  --sleep 1.5 > raw/scrape.log 2>&1 &

tail -f raw/scrape.log     # progress; Ctrl-C the tail, not the job
```

390 laws x 2 languages, ~4-6 s each -> **50-100 min**; expect some 429 retries.
If you get repeated `Temporarily Offline`, re-run the same command later — it skips
cached laws — or with `--sleep 3`.

Resume check:

```bash
python - <<'PY'
import json, collections
c = collections.Counter()
for line in open("raw/scraped_legal.jsonl", encoding="utf-8"):
    r = json.loads(line); c[r["lang"]] += 1
print(dict(c))
PY
```

Gate: roughly equal `ar`/`en` counts, ~350-500 each (some laws only exist in one
language or lack a snapshot). If one language is far lower, the scraper needs more
retries — rerun it.

Build the frozen parallel corpus:

```bash
python -m sc.data.build_corpus \
  --released raw/legal_corpus.parquet \
  --scraped raw/scraped_legal.jsonl \
  --out data/frozen/corpus.parquet
```

It prints `parallel laws: N` (expect ~250) and writes `data/frozen/extraction_check.csv`.

Gate:

```bash
python - <<'PY'
import pandas as pd
d = pd.read_csv("data/frozen/extraction_check.csv")
print(d.describe())
PY
```

Accept if median token Jaccard vs the released text is >= 0.90. Earlier spot checks on
3 laws gave 0.98; a low value means the HTML extractor grabbed the wrong block —
send me the CSV.
Stop here if `parallel laws < 150`: the paired test loses power.

## 4. Gold labels + audit (GPU, ~10 min)

```bash
python -m sc.data.label_gold \
  --corpus data/frozen/corpus.parquet \
  --benchmark raw/legal_benchmark.parquet \
  --out data/frozen/qa.parquet \
  --device cuda
```

Downloads LaBSE (~1.8 GB) into `hf/`. Prints kept/dropped counts.

Gate 1 — kept fraction:

```bash
python - <<'PY'
import pandas as pd
q = pd.read_parquet("data/frozen/qa.parquet")
print(q.groupby(["corpus", "question_lang"]).size())
print("gold doc lang:", q["gold_lang"].value_counts().to_dict())
PY
```

Accept if >= 60 % kept and both `question_lang` values are present. If kept < 40 %,
rerun with `--min-score 0.25 --min-margin 0.03`; if you distrust top-1 later, tighten
to `--min-score 0.35 --min-margin 0.07`. Keep the `qa.parquet` you finally accept.

Gate 2 — human audit of 150 labels (do this, it is the defense for inferred gold):

```bash
python - <<'PY'
import pandas as pd
a = pd.read_csv("data/frozen/label_audit.csv")
print(len(a), a.columns.tolist())
a.sample(min(150, len(a)), random_state=0).to_csv("raw/label_audit_150.csv", index=False)
PY
```

Open `raw/label_audit_150.csv` next to the released `legal_benchmark.parquet`
(carry `qa_id` back to `benchmark:<row>`), check the 150 `answer` vs `gold_doc`
title. Record the error rate in `results/label_audit_notes.md` (yes/no per row).
Above ~15 % errors: tighten thresholds and rerun.

## 5. Translate the missing question (~10 min)

```bash
python -m sc.data.translate_qa \
  --qa data/frozen/qa.parquet \
  --out data/frozen/qa.parquet \
  --device cuda
```

NLLB-200 distilled (~2.4 GB). Prints `bilingual fill rate` — gate: `100.0%`.
It is cached in `data/frozen/qa.cache.jsonl`, so re-runs are free.

Native check of 100 translated questions:

```bash
python - <<'PY'
import pandas as pd
q = pd.read_parquet("data/frozen/qa.parquet")
q.sample(min(100, len(q)), random_state=0)[
    ["qa_id", "question_ar", "question_en"]].to_csv("raw/translation_audit_100.csv", index=False)
PY
```

Have an Arabic speaker score each translated item (adequate / meaning changed /
dialect artifact) and keep the notes with the audit in `results/`.

## 6. Probe one shard before the grid (~5 min)

Checks model download, prefix handling and per-config timing:

```bash
python -m sc.evalrun \
  --corpus-parquet data/frozen/corpus.parquet \
  --qa-parquet data/frozen/qa.parquet \
  --out-dir results/probe \
  --corpus legal --doc-lang en --model e5-large \
  --units token --token-sizes 64 --overlaps 0 \
  --device cuda --max-queries 20
```

Gate: finishes and `results/probe/results_legal_en_e5-large.parquet` has 20 rows per
query language. Add `--max-queries 200` for a timing extrapolation (full shard =
24 configs; expect 1-3 h per shard on one modern GPU).

## 7. Compile and submit KFP

Compile (in the notebook, from the repo root so paths stay simple):

```bash
cd ~/sar-gnn-workspace
export SC_CORPORA=legal            # add ",travel" only after travel corpus exists
export SC_PVC=sar-gnn-workspace
export SC_MOUNT=/mnt/sc
export SC_IMAGE=pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime   # or your registry copy
python repo/pipeline/pipeline.py pipeline.yaml
grep -c "nvidia.com/gpu" pipeline.yaml   # expect 8 (limit + affinity x 4 shards)
```

The DAG: `check_inputs` -> 4 GPU shards **run serially** (`SC_SHARD_SERIAL=1`, do not
unset it while on a RWO claim) -> `aggregate`. Each shard is one (corpus, doc lang,
model); each task requests 1 GPU, 4 CPUs, 32 GiB, 12 h timeout.

Submit from the notebook:

```python
import kfp
client = kfp.Client(host="<your kfp host>")   # from 0(b)
client.create_run_from_pipeline_package(
    "pipeline.yaml",
    arguments={
        "repo_root": "/mnt/sc/repo",
        "data_root": "/mnt/sc/data/frozen",
        "out_root":  "/mnt/sc/results",
        "units": "token,char,article",
        "device": "cuda",
        "reps": 2000,
    },
    run_name="chunk-lang-legal-v1",
    namespace="safia-bokreta",
)
```

Or upload `pipeline.yaml` in the KFP UI and edit the run parameters the same way.

What has to be true for pods: `repo/`, `data/frozen/corpus.parquet`, `data/frozen/qa.parquet`
visible at `/mnt/sc/...`. That is why step 0(a) matters: `$PWD` must be the PVC root.
Pods will `pip install` sentence-transformers/faiss-gpu-cu12 on start (~3 min) and
download E5/BGE into `/mnt/sc/hf` on first use (~5 GB shared across shards).

## 8. Collect results

When `aggregate` finishes, on the notebook:

```bash
ls results/
# metrics_test_selected.csv   per-cell test metrics (both query languages)
# interaction_test.csv        DiD rows: corpus, unit, model, lang_query, size pair, estimate, CI, p
# summary.md                  human-readable summary
# fig_interaction.png         gap vs size, one panel per unit
cat results/summary.md
```

Read `interaction_test.csv` as: rows where the CI excludes 0 are sizes where the
Arabic/English gap moves differently between the two languages. Cross-lingual cells
(`query_lang != doc_lang`) separate "language of the question" from "language of the
passage". `cov512`/`cov2000` show whether any gap survives equal token budgets.

Keep with the results: `raw/label_audit_150.csv`, `raw/translation_audit_100.csv`,
`data/frozen/extraction_check.csv`, and the frozen `corpus.parquet`/`qa.parquet` —
these are the provenance for the inferred labels.

## 9. Troubleshooting

| symptom | cause / fix |
|---|---|
| scraper: `Temporarily Offline` / 429 a lot | Wayback throttling: re-run (resumable), `--sleep 3`, wait an hour |
| live `uaelegislation.gov.ae` 403 | Imperva; never scrape live, Wayback only |
| `parallel laws` low | one language missing snapshots; re-run scraper to fill gaps; check `raw/scrape.log` |
| label_gold OOM | `--window-tokens 192`, or run on CPU (slow) |
| translate: fill rate < 100 % | re-run (cache); if it persists, send me the missing `qa_id`s |
| pod: `pip` timeouts | PyPI egress blocked -> build `Dockerfile`, `SC_IMAGE=<registry>/sc:1` |
| pod: `ImagePullBackOff` | Docker Hub blocked -> push the same Dockerfile to your registry |
| pod stuck `Pending` | GPU key mismatch (0c) or quota; `kubectl describe pod -n safia-bokreta <pod>` |
| shard fails at mount | RWO claim grabbed by another node -> ensure serial shards (`SC_SHARD_SERIAL=1`) |
| aggregate: `WARNING: dev split empty` | too few QAs to hash a dev split; results still computed but overlap choice is not held out — check `qa.parquet` size |
| E5/BGE download fails | HF token/egress; pre-download with `huggingface-cli download` into `hf/` |
