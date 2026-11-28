# Backpropagation and Training Mechanics Experiment Quickstart

This page maintains environment creation, re-entry, and common troubleshooting. For page, workload, and evidence status, see the [experiment asset table](./experiment_assets.md); for global Profile constraints, see the [model, execution stack, and environment asset table](../../docs/gpu_environment_assets.md). All commands below are run from the repository root.

<a id="train-cpu-quickstart"></a>

## TRAIN-CPU: CPU framework conformance environment

The basic exercises and answer tests use `BASE-CPU`; use `TRAIN-CPU` when you need to run PyTorch, Transformers, or Accelerate conformance checks. This environment does not produce GPU performance evidence.

```bash
python tools/install_environment_profile.py \
  --profile TRAIN-CPU \
  --env-name llm_train_cpu

conda activate llm_train_cpu
python tools/register_notebook_runtime.py --check
python -m ipykernel install --user \
  --name llm_train_cpu \
  --display-name "Python (llm_train_cpu)"
python -m jupyter lab
```

Batch-check the 10 pages in 2.3 that have already been wired to mature frameworks:

```bash
python tools/test_framework_conformance.py \
  --all-part02 \
  --profile TRAIN-CPU \
  --require-passed
```

<a id="train-cuda-mechanism-quickstart"></a>

## TRAIN-CUDA-MECHANISM: single-GPU training mechanism environment

Gradient accumulation, mixed-precision backward, activation checkpointing, and activation offload use this environment. Distributed training, full SFT/preference optimization, and Serving use separate Profiles.

| Item | Fixed conditions |
|:---|:---|
| Covered pages | Part 02 · 11, Mixed-Precision Backward, Part 02 · 19, Part 02 · 42 |
| System and hardware | Linux; 1 CUDA GPU; Profile minimum reference memory 8 GiB; the default matrix targets 12 GB-class GPUs; at least 16 GiB of host memory is recommended |
| Driver and CUDA | The host NVIDIA driver must support CUDA 12.8; the driver is not installed by pip |
| Python and PyTorch | Python 3.11 or 3.12; PyTorch `2.11.0+cu128` |
| Dependency entry points | Install `requirements/torch-cu128.txt` and `requirements/training-mechanism.txt` in order |
| Model and inputs | All four pages share `Qwen/Qwen2.5-0.5B`; the first run downloads the model and tokenizer; training batches are built from fixed text, and no external dataset is downloaded |
| Environment isolation | Do not install together with vLLM, SGLang, LLM Compressor, or DeepSpeed |
| Run entry point | Start JupyterLab from the repository root and select the Kernel registered by this environment |
| Success gate | `pip check` reports no conflicts, the Profile returns `status=ok`, and CUDA is available in the notebook |

FP16 is the default low-precision candidate; choose BF16 only when both the hardware and PyTorch report support. The disk required for installation mainly comes from the PyTorch CUDA wheel, runtime libraries, and the model cache; before creating the environment, reserve enough space for the Conda environment and the Hugging Face cache. After the model download is complete, you can change `LOCAL_FILES_ONLY` to `True` on each page for offline re-measurement.

A passing Profile preflight only means the environment meets the conditions for running; it does not guarantee that each page's default workload fits in memory. An 8 GiB environment should follow the order in section 5.1 of each page to shorten the sequence length or reduce the batch size, and use a new run label; results after shrinking cannot be merged directly with the default matrix.

### One-click creation (recommended)

```bash
python tools/install_environment_profile.py \
  --profile TRAIN-CUDA-MECHANISM \
  --env-name llm_train_mechanism_cu128

conda activate llm_train_mechanism_cu128
python tools/register_notebook_runtime.py --check
python -m ipykernel install --user \\
  --name llm_train_mechanism_cu128 \\
  --display-name "Python (llm_train_mechanism_cu128)"
python -m jupyter lab
```

The installer creates an isolated environment, installs dependencies, registers the repository runtime, and runs `pip check` and the Profile preflight. The `ipykernel install` command above explicitly registers a Jupyter Kernel with the same name. Add `--dry-run` to only check the installation plan; when dependency mixing occurs in an existing environment, create a new environment rather than overwriting packages one by one.

### Manual creation

```bash
conda create -n llm_train_mechanism_cu128 python=3.12 -y
conda activate llm_train_mechanism_cu128

conda env config vars set PYTHONNOUSERSITE=1 PYTHONPATH=
conda deactivate
conda activate llm_train_mechanism_cu128

python -m pip install --upgrade pip
python -m pip install -r requirements/torch-cu128.txt
python -m pip install -r requirements/training-mechanism.txt

python tools/register_notebook_runtime.py
python -m pip check
python tools/environment_preflight.py --profile TRAIN-CUDA-MECHANISM

python -m ipykernel install --user \
  --name llm_train_mechanism_cu128 \
  --display-name "Python (llm_train_mechanism_cu128)"
python -m jupyter lab
```

Only when `pip check` reports no conflicts, the Profile preflight returns `status=ok`, and the notebook's `sys.executable` points to the current environment can you change the page's `RUN_MODE` from `dry_run` to `real_gpu`.

The first `real_gpu` execution requires access to Hugging Face Hub. When using a SOCKS proxy, the topic dependencies already include `socksio`; if the download still fails, check the proxy variables and Hub connectivity first, and do not install dependencies temporarily inside the notebook. The four pages resolve the requested revision to the actual commit and write the commit into the result JSON; the same round of comparison must use the same commit.

### First verification order

Run in the order of “numerical path first, state strategy next”:

1. Mixed-precision backward: first verify dtype, finite values, loss scale, and skip semantics;
2. Part 02 · 11 Gradient Accumulation: then verify the effective batch, update consistency, and the memory–time trade-off;
3. Part 02 · 19 Activation Checkpointing: compare saving and recomputation;
4. Part 02 · 42 Activation Offload: finally introduce CPU–GPU transfer.

### Subsequent re-measurement

```bash
conda activate llm_train_mechanism_cu128
python tools/register_notebook_runtime.py --check
python tools/environment_preflight.py --profile TRAIN-CUDA-MECHANISM
python -m jupyter lab
```

## Common exception entry points

| Symptom | Handling |
|:---|:---|
| The notebook cannot import `tools` | Run `python tools/register_notebook_runtime.py` in the repository root and restart the Kernel |
| The environment has been created but is missing `torch`, `jupyter`, or `ipykernel` | The one-click installation was interrupted; after activating the environment, rerun `requirements/torch-cu128.txt` and `requirements/training-mechanism.txt` in order, then run registration and preflight |
| `pip check` reports cross-environment conflicts | Stop the experiment and create a new environment according to the Profile on this page |
| CUDA or PyTorch preflight fails | Keep `RUN_MODE=dry_run` and check driver compatibility with the cu128 build |
| Model or tokenizer download fails | Check the Hub, proxy, and cache directory; once the cache is complete, you can set `LOCAL_FILES_ONLY=True` |
| The candidate used a different model commit | Stop the comparison, clean up that run label, and have all candidates reload the same resolved commit |
| FP16 produces non-finite gradients | Record the loss scale, skipped updates, and the failure; do not count skipped samples as ordinary updates |
| checkpoint or offload results are inconsistent | First check the random state, in-place modifications, saved tensors, and the gradient comparison protocol |
| Only a theoretical memory ledger is available | This result is still CPU mechanism evidence, not GPU peak evidence |
