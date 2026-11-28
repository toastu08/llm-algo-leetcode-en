# Deployment and Heterogeneous Experiment Quickstart

The deployment topic's single-GPU real backend experiments reuse `INF-VLLM-011-CU128`. This environment is used for the loading, request, and serving benchmarks of Part 02 · 66, 67, 72, 82, and 83; it is not used to generate quantized artifacts and does not carry multi-GPU communication experiments. vLLM provides a matching PyTorch stack, so do not install `requirements/torch-cu128.txt` first, and do not append SGLang, torchao, or quantization-training dependencies to the same environment.

## One-Command Creation

Run from the repository root:

```bash
PIP_INDEX_URL=https://pypi.org/simple \
PIP_DEFAULT_TIMEOUT=120 \
PIP_RETRIES=8 \
python tools/install_environment_profile.py \
  --profile INF-VLLM-011-CU128 \
  --env-name llm_deploy_vllm_cu128

conda activate llm_deploy_vllm_cu128
python -m jupyter lab
```

`--dry-run` only shows the Profile, requirements, and constraints without creating or modifying the environment:

```bash
python tools/install_environment_profile.py \
  --profile INF-VLLM-011-CU128 \
  --env-name llm_deploy_vllm_cu128 \
  --dry-run
```

## Manual Creation

When you need to diagnose the installation stage by stage, use the same dependency order as the Profile:

```bash
conda create -n llm_deploy_vllm_cu128 python=3.12 -y
conda env config vars set -n llm_deploy_vllm_cu128 \
  PYTHONNOUSERSITE=1 PYTHONPATH=
conda activate llm_deploy_vllm_cu128

PIP_INDEX_URL=https://pypi.org/simple \
PIP_DEFAULT_TIMEOUT=120 \
PIP_RETRIES=8 \
python -m pip install -r requirements/inference-vllm.txt \
  -c requirements/inference-vllm-cu128-constraints.txt

python tools/register_notebook_runtime.py
python -m pip check
python tools/environment_preflight.py --profile INF-VLLM-011-CU128
python -m ipykernel install --user \
  --name llm_deploy_vllm_cu128 \
  --display-name "Python (llm_deploy_vllm_cu128)"
```

`requirements/inference-vllm.txt` already brings in the base dependencies, JupyterLab, and ipykernel. When installing manually, you do not need to install Jupyter separately.

## Resuming After an Interrupted Installation

If the environment has already been created and is confirmed to belong to the same Profile, keep the pip and Hugging Face caches and continue with `--reuse`:

```bash
PIP_INDEX_URL=https://pypi.org/simple \
PIP_DEFAULT_TIMEOUT=120 \
PIP_RETRIES=8 \
python tools/install_environment_profile.py \
  --profile INF-VLLM-011-CU128 \
  --env-name llm_deploy_vllm_cu128 \
  --reuse
```

When the installer writes `PYTHONNOUSERSITE=1` and clears `PYTHONPATH`, an environment-variable override prompt means that user packages and external Python paths are being isolated; treat it as a problem only if the subsequent preflight fails. If the environment identity is unclear, the dependencies have already been overwritten by another backend, or `pip check` cannot pass, create a new environment instead of replacing packages one by one in the old one.

## Subsequent Re-measurement

After re-entering the environment, first check the interpreter, the repository runtime, and the Profile:

```bash
conda activate llm_deploy_vllm_cu128
which python
python --version
python -m pip check
python tools/register_notebook_runtime.py --check
python tools/environment_preflight.py --profile INF-VLLM-011-CU128
python -m jupyter lab
```

Select `Python (llm_deploy_vllm_cu128)` in the Notebook. If the repository runtime has just been registered, restart the Kernel before importing `tools`.

## Completion Gate

The environment may enter real backend experiments only when all of the following conditions hold:

- `python -m pip check` reports no dependency conflicts;
- The Profile preflight returns `status=ok` and `ready=true`;
- `sys.executable` is inside `llm_deploy_vllm_cu128`;
- CUDA is available, and the actual PyTorch / CUDA / vLLM versions match the Profile;
- The Notebook can import the repository `tools` from a subdirectory;
- The GPU is not occupied by another model service or Notebook.

## Common Exceptions

| Symptom | What to check first | How to handle |
|:---|:---|:---|
| Download speed is low or the mirror returns 404 | Whether the current index has synced the target wheel | Stop the current installation, keep the caches, switch to an accessible index, and then run with `--reuse`; do not start several pip processes in parallel |
| `No module named jupyter` | Whether only part of the dependencies were installed and whether the installer finished | Continue installing `requirements/inference-vllm.txt`; do not install extra packages outside the environment |
| `tools` cannot be imported | Whether the repository runtime registration matches the Kernel | Run the registration script, restart the Kernel, and then check `sys.executable` |
| vLLM runs out of memory at startup | Free memory, model processes, and `gpu_memory_utilization` | Stop other GPU processes first; adjust workload parameters in the experiment assets and project pages |
| The model loads but the target low-precision path does not take effect | Loader, actual data type, compute kernel, and fallback logs | Mark the result as a functional path; do not form a low-precision performance conclusion |
| An SGLang, llama.cpp, or multi-GPU environment is needed | Whether an independent Profile already exists | Use an independent environment and result label; do not append another backend to this environment |

For specific models, workloads, project order, and result paths, see the [Experiment Asset Registry](./experiment_assets.md).
