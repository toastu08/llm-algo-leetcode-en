# LLM Architecture Evolution Experiment Quickstart

Create the environment according to this page on the first run; when re-entering the environment or when an installation is interrupted, use the corresponding recovery command. For models, workloads, result paths, actual environments, and hardware snapshots, see the [experiment asset table](./experiment_assets.md) and the result JSON; for Profiles and isolation relationships, see the [environment asset index](../../docs/gpu_environment_assets.md). All commands below are run from the repository root.

<a id="arch-cuda-mechanism-quickstart"></a>

## ARCH-CUDA-MECHANISM: single-GPU architecture mechanism environment

The mechanism GPU experiments for 44, 45, ARCH-MLA, and ARCH-HYBRID-MEMORY use this environment. When a real model snapshot, an inference serving backend, or multi-GPU MoE is required, switch to the corresponding environment configuration (Profile).

### Installation stages

The installer completes the following stages in the order registered in the environment configuration:

```text
Create the Conda environment and enable path isolation
→ requirements/torch-cu128.txt: PyTorch and the CUDA 12.8 runtime
→ requirements/architecture.txt: Transformers, data tools, and topic dependencies
  └─ requirements/base.txt: JupyterLab, ipykernel, and general Notebook dependencies
→ Register the repository tools runtime
→ pip check and ARCH-CUDA-MECHANISM pre-check
→ Register a Jupyter kernel with the same name
```

When the log stops at some `pip install -r`, it is still in the dependency installation stage; a warning about overriding `PYTHONPATH` means the installer is clearing system or ROS path pollution, not an installation failure. Only when “environment installation and pre-check complete” appears do all the stages above finish.

### One-click creation (recommended)

```bash
python tools/install_environment_profile.py \
  --profile ARCH-CUDA-MECHANISM \
  --env-name llm_arch_cu128

conda activate llm_arch_cu128
python -m jupyter lab
```

The installer creates the isolated environment, installs the dependencies registered in the environment configuration, registers the repository runtime, runs `pip check` and the environment pre-check, and registers a Jupyter kernel with the same name. Add `--dry-run` to check the plan first; when dependencies have already been mixed, create a new environment rather than overwriting packages one by one in the old environment.

### Resuming after an interruption

If the environment has already been created but the installation was interrupted during PyTorch or topic dependency installation, first activate the same environment and resume from the interrupted stage, then let the installer complete registration, the pre-check, and Jupyter kernel installation:

```bash
conda activate llm_arch_cu128

# Run this line first if interrupted during the torch-cu128.txt stage; skip it if already complete.
python -m pip install -r requirements/torch-cu128.txt \
  --timeout 120 \
  --retries 8

# Run this if interrupted during the architecture.txt stage; it also installs the Jupyter dependencies in base.txt.
python -m pip install -r requirements/architecture.txt \
  --timeout 120 \
  --retries 8

python tools/install_environment_profile.py \
  --profile ARCH-CUDA-MECHANISM \
  --env-name llm_arch_cu128 \
  --reuse
```

Use `--reuse` only when `llm_arch_cu128` is confirmed to belong to this environment configuration. If `pip check` reports an unexplained cross-stack conflict, recreate with a new environment name instead of overwriting packages one by one in the old environment.

### Manual creation

```bash
conda create -n llm_arch_cu128 python=3.12 -y
conda activate llm_arch_cu128

conda env config vars set PYTHONNOUSERSITE=1 PYTHONPATH=
conda deactivate
conda activate llm_arch_cu128

python -m pip install --upgrade pip
python -m pip install -r requirements/torch-cu128.txt
python -m pip install -r requirements/architecture.txt

python tools/register_notebook_runtime.py
python -m pip check
python tools/environment_preflight.py --profile ARCH-CUDA-MECHANISM

python -m ipykernel install --user \
  --name llm_arch_cu128 \
  --display-name "Python (llm_arch_cu128)"
python -m jupyter lab
```

Only when `pip check` reports no conflicts, the environment pre-check returns `status=ok`, and the Notebook's `sys.executable` points to this environment can the page's `RUN_MODE` be changed from `dry_run` to `real_gpu`.

After completion, select `Python (llm_arch_cu128)` in the Notebook and run the following minimal check:

```python
import sys
import torch

print(sys.executable)
print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
```

### Subsequent re-testing

```bash
conda activate llm_arch_cu128
python tools/register_notebook_runtime.py --check
python tools/environment_preflight.py --profile ARCH-CUDA-MECHANISM
python -m jupyter lab
```

## Project and inference serving environments

60, 71, 77, 78, and 61 reuse the structural identity of the mechanism pages, but projects must re-fix the model snapshot, tokenizer, inputs, length ladder, and execution stack. When vLLM, SGLang, dedicated sparse compute kernels, or multi-GPU MoE are required, use a separate environment configuration; do not append project backend dependencies to `ARCH-CUDA-MECHANISM`.

## Common issue entry points

| Symptom | Action |
|:---|:---|
| The Notebook cannot import `tools` | Run `python tools/register_notebook_runtime.py` from the repository root and restart the Jupyter kernel |
| `pip check` reports a cross-environment conflict | Stop the experiment and create a new environment according to the environment configuration on this page |
| The CUDA or PyTorch pre-check fails | Keep `RUN_MODE=dry_run` and check driver compatibility with the cu128 build |
| The model or data download fails | Check the proxy transfer dependency and cache directory; do not record credentials in the Notebook |
| The sparse, MLA, or SSM path is not supported | Record the capability check failure; do not continue to claim the target mechanism has executed after a fallback |
| The result contains only environment information | The result is still a pre-check, not a mechanism benchmark |
