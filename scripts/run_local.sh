#!/usr/bin/env bash
# Run the 4 shards + aggregate inside the notebook pod.
#
# The safia-bokreta namespace quota (kf-resource-quota) allows 1 GPU total and
# the notebook pod holds it, so Kubernetes Jobs requesting nvidia.com/gpu are
# rejected while the notebook runs. The notebook itself has the device, so run
# here. Completed shards leave results/results_legal_<lang>_<model>.parquet and
# are skipped on re-run (container restarts kill the process, not the files).
#
#   nohup bash scripts/run_local.sh > ~/results/shards_local.log 2>&1 &
set -euo pipefail
cd "$HOME"
export HF_HOME=${HF_HOME:-$HOME/hf}
export PYTHONPATH=${PYTHONPATH:-$HOME/chunk-lang-gap/src}
export TOKENIZERS_PARALLELISM=false
REPS=${REPS:-2000}

for lang in en ar; do
  for model in e5-large bge-m3; do
    f="results/results_legal_${lang}_${model}.parquet"
    if [ -f "$f" ]; then echo "[$(date +%T)] skip $lang $model (exists)"; continue; fi
    echo "[$(date +%T)] shard legal $lang $model"
    python -m sc.evalrun \
      --corpus-parquet data/frozen/corpus.parquet \
      --qa-parquet data/frozen/qa.parquet \
      --out-dir results --corpus legal \
      --doc-lang "$lang" --model "$model" \
      --units token,char,article --device cuda
  done
done

echo "[$(date +%T)] aggregate"
python -m sc.aggregate --results-dir results --reps "$REPS"
echo "[$(date +%T)] done"
