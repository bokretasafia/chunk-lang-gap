#!/usr/bin/env bash
# Run the eval shards + aggregate as plain Kubernetes Jobs (no KFP API needed).
#
# Shards run sequentially: the workspace PVC is ReadWriteOnce and already attached
# to the notebook's node, so every pod must land on that node, one at a time.
#
#   DRY=1 scripts/run_shards.sh          # print the manifests only
#   scripts/run_shards.sh                # apply, wait, then aggregate
#
# Overridables: NS SC_NODE SC_PVC SC_IMAGE REPO DATA OUT SC_CORPUS UNITS REPS
set -euo pipefail

NS=${NS:-safia-bokreta}
NODE=${SC_NODE:-worker4}
PVC=${SC_PVC:-chunk-lang-gap-workspace}
IMAGE=${SC_IMAGE:-pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime}
MNT=${SC_MOUNT:-/mnt/sc}
REPO=${REPO:-$MNT/chunk-lang-gap}
DATA=${DATA:-$MNT/data/frozen}
OUT=${OUT:-$MNT/results}
CORPUS=${SC_CORPUS:-legal}
UNITS=${UNITS:-token,char,article}
REPS=${REPS:-2000}
DRY=${DRY:-0}

GPU_PKGS="'sentence-transformers>=3.2' 'transformers>=4.44' 'faiss-gpu-cu12>=1.8' 'pyarrow>=15,<18' 'pandas>=2.1' 'numpy>=1.26' 'tqdm>=4.66'"
CPU_PKGS="'pandas>=2.1' 'numpy>=1.26' 'pyarrow>=15,<18' 'matplotlib>=3.8' 'tabulate>=0.9'"

manifest() {  # name gpu(1/0) pip-pkgs command
  local name=$1 gpu=$2 pkgs=$3 cmd=$4 gpu_res=""
  if [ "$gpu" = "1" ]; then
    gpu_res=$'\n            nvidia.com/gpu: "1"'
  fi
  cat <<EOF
apiVersion: batch/v1
kind: Job
metadata:
  name: $name
  namespace: $NS
spec:
  backoffLimit: 0
  activeDeadlineSeconds: 43200
  template:
    metadata:
      labels: {app: sc-shard}
    spec:
      restartPolicy: Never
      nodeSelector:
        kubernetes.io/hostname: $NODE
      containers:
      - name: run
        image: $IMAGE
        command: ["bash", "-lc", "$cmd"]
        env:
        - {name: HF_HOME, value: "$MNT/hf"}
        - {name: PYTHONPATH, value: "$REPO/src"}
        - {name: TOKENIZERS_PARALLELISM, value: "false"}
        resources:
          requests: {cpu: "4", memory: 32Gi}
          limits:
            cpu: "4"
            memory: 32Gi$gpu_res
        volumeMounts:
        - {name: ws, mountPath: "$MNT"}
      volumes:
      - name: ws
        persistentVolumeClaim: {claimName: $PVC}
EOF
}

run_job() {  # name yaml
  local name=$1 yaml=$2
  if [ "$DRY" = "1" ]; then
    printf '%s\n---\n' "$yaml"
    return
  fi
  kubectl -n "$NS" delete job "$name" --ignore-not-found >/dev/null 2>&1 || true
  printf '%s\n' "$yaml" | kubectl -n "$NS" apply -f -
  echo "  waiting for $name ..."
  local done_at=$(( $(date +%s) + 46800 ))
  while :; do
    local state
    state=$(kubectl -n "$NS" get job "$name" \
      -o jsonpath='{.status.conditions[?(@.type=="Complete")].status}|{.status.conditions[?(@.type=="Failed")].status}' \
      2>/dev/null || echo "|")
    case "$state" in
      "True|"*) echo "  $name complete"; return 0 ;;
      *"|True") echo "  $name FAILED; last logs:"
                kubectl -n "$NS" logs -l job-name="$name" --tail=80 || true
                return 1 ;;
    esac
    if [ "$(date +%s)" -gt "$done_at" ]; then
      echo "  $name timed out after 13h"; return 1
    fi
    sleep 60
  done
}

for lang in en ar; do
  for model in e5-large bge-m3; do
    name="sc-$CORPUS-$lang-${model//./-}"
    cmd="pip install --no-cache-dir -q $GPU_PKGS && python -m sc.evalrun --corpus-parquet $DATA/corpus.parquet --qa-parquet $DATA/qa.parquet --out-dir $OUT --corpus $CORPUS --doc-lang $lang --model $model --units $UNITS --device cuda"
    run_job "$name" "$(manifest "$name" 1 "$GPU_PKGS" "$cmd")"
  done
done

agg="sc-$CORPUS-aggregate"
acmd="pip install --no-cache-dir -q $CPU_PKGS && python -m sc.aggregate --results-dir $OUT --reps $REPS"
run_job "$agg" "$(manifest "$agg" 0 "$CPU_PKGS" "$acmd")"

[ "$DRY" = "1" ] || echo "done: shards + aggregate under $OUT"
