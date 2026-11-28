# Communication and Parallelism Experiment Quickstart

This page covers creating, restoring, and pre-checking the CPU multiprocess conformance environment and the real multi-GPU mechanism environment. For page, workload, result paths, actual environments, and hardware snapshots, see the [experiment asset table](./experiment_assets.md) and the result JSON; exact Profile definitions are maintained in the registry, and for isolation relationships see the [environment asset index](../../docs/gpu_environment_assets.md). All commands below are run from the repository root.

<a id="par-cpu-quickstart"></a>

## PAR-CPU: two-process framework conformance environment

The basic exercises and answer tests can use `BASE-CPU`; use `PAR-CPU` when you need to check Gloo collectives, DTensor, context splitting, or the Pipeline API. Framework conformance starts two short-lived CPU processes locally by default and does not produce evidence about NCCL, GPU bandwidth, or scaling efficiency.

```bash
python tools/install_environment_profile.py \
  --profile PAR-CPU \
  --env-name llm_parallel_cpu

conda activate llm_parallel_cpu
python tools/environment_preflight.py --profile PAR-CPU
python tools/test_framework_conformance.py \
  --all-part02 \
  --profile PAR-CPU \
  --require-passed
```

If an environment with the same Profile already exists, add `--reuse` at the end of the install command. Framework conformance in a Notebook establishes a local Gloo rendezvous on its own and destroys the process group after it finishes; if the previous run was forcibly interrupted, restart the Kernel before running that cell again.

<a id="par-cuda-mechanism-quickstart"></a>

## PAR-CUDA-MECHANISM: dual-GPU communication mechanism environment

27–29, 46–48, PAR-CONTEXT, and PAR-REPLICA use this environment. A real collective requires at least two visible CUDA GPUs; a single-GPU environment keeps `RUN_MODE=dry_run` and only runs CPU mechanisms, tests, and experiment-plan registration.

### One-step creation (recommended)

```bash
python tools/install_environment_profile.py \
  --profile PAR-CUDA-MECHANISM \
  --env-name llm_parallel_cu128

conda activate llm_parallel_cu128
python -m jupyter lab
```

Before installing, you can add `--dry-run` to view the plan. Use `--reuse` for an existing environment only when its dependencies still belong to the same Profile; vLLM, SGLang, and other backends that bundle their own PyTorch version should keep separate environments.

### Manual creation

```bash
conda create -n llm_parallel_cu128 python=3.12 -y
conda activate llm_parallel_cu128

python -m pip install --upgrade pip
python -m pip install -r requirements/torch-cu128.txt \
  --extra-index-url https://pypi.org/simple
python -m pip install -r requirements/distributed.txt

python tools/register_notebook_runtime.py
python -m pip check
python tools/environment_preflight.py --profile PAR-CUDA-MECHANISM

python -m ipykernel install --user \
  --name llm_parallel_cu128 \
  --display-name "Python (llm_parallel_cu128)"
python -m jupyter lab
```

### Subsequent re-measurement

```bash
conda activate llm_parallel_cu128
python tools/register_notebook_runtime.py --check
python tools/environment_preflight.py --profile PAR-CUDA-MECHANISM
python -m jupyter lab
```

In a Notebook, use `sys.executable` to confirm that the interpreter belongs to the current environment. Enable real multi-GPU runs only when `pip check` reports no conflicts, the Profile pre-check passes, and `torch.cuda.device_count() >= 2`.

## Distributed inference environment

The mechanism experiments for PAR-REPLICA still use `PAR-CUDA-MECHANISM` and only verify load distribution across independent GPU replicas. Evidence about real requests, caches, and tail latency for vLLM / SGLang uses separate Profiles, is registered by the distributed inference project, and is not additionally installed in this environment.

## Ray environment selection

The current mechanism environment does not install Ray. 27–29, 46–48, PAR-CONTEXT, and PAR-REPLICA use `torchrun + torch.distributed + NCCL` directly, avoiding mixing actor startup, scheduling waits, or object-store time into collective mechanism results.

Cross-node training orchestration uses the planned `PAR-TRAIN-CLUSTER-RAY`, and cluster Serving orchestration uses the planned `PAR-SERVING-RAY`. Both currently only register responsibilities and are not added to `requirements/distributed.txt`; for applicable projects, evidence boundaries, and construction status, see the [experiment asset table](./experiment_assets.md) in one place.

## Common failure entry points

| Symptom | Action |
|:---|:---|
| `No module named 'tools'` | Run `python tools/register_notebook_runtime.py` in the repository root and restart the Kernel |
| `pip check` reports a vLLM / torch / xformers conflict | Stop overwriting the installation and rebuild a separate environment for this Profile |
| Only one GPU is detected | Keep `dry_run`; do not write single-process replication as NCCL evidence |
| NCCL initialization fails | Check visible devices, drivers, process counts, and the rank-to-device mapping; keep the failure logs |
| The run hangs | Check whether every rank enters the same collective, and set an experiment timeout |
| Cross-machine networking or RDMA is not configured | Complete the single-machine dual-GPU baseline first; use a new topology and run label for cross-machine results |
