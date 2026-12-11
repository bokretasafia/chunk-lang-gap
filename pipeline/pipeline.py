"""KFP v2 pipeline: one GPU shard per (corpus, document language, model), then aggregate.

Data is expected on a PVC mount (freeze it first with the scraper on a machine with
internet). Set SC_PVC to mount it into the pods; if unset, the image must already
contain the code and data at repo_root/data_root.

Compile:  python pipeline/pipeline.py pipeline.yaml
"""
import json
import os
import sys

from kfp import compiler, dsl

try:  # provided by the separate kfp-kubernetes package
    from kfp import kubernetes as k8s
except ImportError:  # pragma: no cover
    k8s = None

IMAGE = os.environ.get("SC_IMAGE", "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime")
PVC = os.environ.get("SC_PVC", "")
MOUNT = os.environ.get("SC_MOUNT", "/mnt/sc")

SHARDS = [
    dict(corpus=c, doc_lang=d, model=m)
    for c in os.environ.get("SC_CORPORA", "legal").split(",") if c.strip()
    for d in ("ar", "en")
    for m in ("e5-large", "bge-m3")
]
SERIAL = os.environ.get("SC_SHARD_SERIAL", "1") == "1"
# RWO claims (e.g. ceph rbd home) can only attach to one node at a time; pin the
# shards to the node that already holds the volume, e.g. the notebook's node.
NODE = os.environ.get("SC_NODE", "")

GPU_PKGS = [
    "sentence-transformers>=3.2", "transformers>=4.44", "faiss-gpu-cu12>=1.8",
    "pyarrow>=15", "pandas>=2.1", "numpy>=1.26", "tqdm>=4.66",
]
CPU_PKGS = ["pandas>=2.1", "numpy>=1.26", "pyarrow>=15", "matplotlib>=3.8", "tabulate>=0.9"]


def _mount(task):
    if PVC:
        if k8s is None:
            raise SystemExit("SC_PVC is set but kfp-kubernetes is not installed "
                             "(pip install kfp-kubernetes)")
        k8s.mount_pvc(task, pvc_name=PVC, mount_path=MOUNT)


def _gpu(task):
    task.set_accelerator_limit(1)
    task.set_accelerator_type("nvidia.com/gpu")


def _common(task):
    if PVC:
        task.set_env_variable("HF_HOME", f"{MOUNT}/hf")
    task.set_env_variable("TOKENIZERS_PARALLELISM", "false")
    task.set_cpu_limit("4")
    task.set_memory_limit("32Gi")
    if k8s is not None:
        k8s.set_timeout(task, 12 * 3600)
    if NODE:
        if k8s is None:
            raise SystemExit("SC_NODE is set but kfp-kubernetes is not installed")
        k8s.add_node_selector(task, "kubernetes.io/hostname", NODE)
    _mount(task)


@dsl.component(base_image=IMAGE, packages_to_install=["pandas>=2.1", "pyarrow>=15"])
def check_inputs(data_root: str) -> str:
    import pandas as pd

    corpus = pd.read_parquet(f"{data_root}/corpus.parquet")
    qa = pd.read_parquet(f"{data_root}/qa.parquet")
    paired = ((qa["question_ar"].fillna("") != "") & (qa["question_en"].fillna("") != "")).sum()
    msg = (f"docs={len(corpus)} langs={sorted(corpus['lang'].unique())} "
           f"qa={len(qa)} bilingual_pairs={paired} kept={int(qa['keep'].sum())}")
    print(msg)
    if paired < 100:
        raise ValueError(f"too few bilingual pairs ({paired}); run translate_qa.py first")
    return msg


@dsl.component(base_image=IMAGE, packages_to_install=GPU_PKGS)
def run_shard(repo_root: str, data_root: str, out_root: str, spec_json: str,
              units: str, device: str) -> str:
    import json
    import sys

    sys.path.insert(0, repo_root + "/src")
    from sc.evalrun import evaluate_shard

    spec = json.loads(spec_json)
    out = evaluate_shard(
        corpus_parquet=f"{data_root}/corpus.parquet",
        qa_parquet=f"{data_root}/qa.parquet",
        out_dir=out_root,
        corpus=spec["corpus"],
        doc_lang=spec["doc_lang"],
        model=spec["model"],
        units=tuple(units.split(",")),
        device=device,
    )
    print(out)
    return out


@dsl.component(base_image=IMAGE, packages_to_install=CPU_PKGS)
def aggregate(repo_root: str, out_root: str, reps: int = 2000) -> str:
    import sys

    sys.path.insert(0, repo_root + "/src")
    from sc.aggregate import main as agg_main

    agg_main(["--results-dir", out_root, "--reps", str(reps)])
    return f"{out_root}/summary.md"


@dsl.pipeline(name="chunk-lang-interaction",
              description="Does the Arabic/English retrieval gap depend on how text is chunked?")
def pipeline(repo_root: str = "/mnt/sc/repo", data_root: str = "/mnt/sc/data/frozen",
             out_root: str = "/mnt/sc/results", units: str = "token,char,article",
             device: str = "cuda", reps: int = 2000):
    check = check_inputs(data_root=data_root)
    _common(check)

    shard_tasks = []
    prev = None
    for spec in SHARDS:
        shard = run_shard(
            repo_root=repo_root, data_root=data_root, out_root=out_root,
            spec_json=json.dumps(spec), units=units, device=device,
        )
        shard.after(check)
        if SERIAL and prev is not None:  # RWO PVC + shared GPU: one shard at a time
            shard.after(prev)
        _common(shard)
        _gpu(shard)
        shard_tasks.append(shard)
        prev = shard

    agg = aggregate(repo_root=repo_root, out_root=out_root, reps=reps)
    for t in shard_tasks:
        agg.after(t)
    _common(agg)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "pipeline.yaml"
    compiler.Compiler().compile(pipeline, out)
    print(f"compiled -> {out}")
