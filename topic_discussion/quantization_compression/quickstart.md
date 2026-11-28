# Quantization and Compression Experiment Quickstart

This page only answers “how to create or re-enter a runnable environment”. For models, data, candidate matrices, result paths, actual environments, and hardware snapshots, see the [experiment assets table](./experiment_assets.md) and the result JSON; exact Profile definitions are maintained in the registry, and cross-topic isolation relationships are in the [environment asset index](../../docs/gpu_environment_assets.md). All commands below are run from the repository root.

<a id="q-cpu-quickstart"></a>

## Q-CPU: Quantization CPU Framework Conformance Environment

This environment runs the CPU units marked “framework conformance check” in the mechanism pages; it only compares configuration mapping, state transitions, and the numerical semantics of small modules, and does not produce GPU Kernel, memory, or performance conclusions.

```bash
python tools/install_environment_profile.py \
  --profile Q-CPU \
  --env-name llm_quant_cpu

conda activate llm_quant_cpu
python tools/test_framework_conformance.py \
  --all-part02 \
  --profile Q-CPU \
  --require-passed
```

When running Notebooks afterward, choose `Python (llm_quant_cpu)`. Checks such as QAT that rely only on official PyTorch reference operators still use `BASE-CPU` and do not require switching to this environment.

<a id="q-cuda-mechanism-quickstart"></a>

## Q-CUDA-MECHANISM: Quantization Mechanism Environment

25, 40, 41, 53, 54, Mixed-bit, QAT, and the quantized artifact generation stage of Part 05·04 use this independent environment. It does not install vLLM or SGLang, and it is not mixed with the Serving environment.

### One-Click Creation (Recommended)

Run the following command from the repository root. The installer reads `requirements/environment-profiles.json`, then in order creates the environment, writes the `PYTHONNOUSERSITE` / `PYTHONPATH` isolation variables required by the Profile, installs dependencies, registers the repository's shared runtime, runs `pip check` and the Profile pre-check, and registers a Jupyter Kernel of the same name; an existing environment is not overwritten by default.

```bash
python tools/install_environment_profile.py \
  --profile Q-CUDA-MECHANISM \
  --env-name llm_quant_cu128

conda activate llm_quant_cu128
python -m jupyter lab
```

Add `--dry-run` when you need to inspect the installation plan first. Add `--reuse` only when you have explicitly confirmed that the existing environment still belongs to the same Profile; when dependency conflicts appear, create a new environment instead of overwriting packages one by one in the original environment.

### Manual Creation

```bash
conda create -n llm_quant_cu128 python=3.12 -y
conda activate llm_quant_cu128

python -m pip install --upgrade pip
python -m pip install -r requirements/torch-cu128.txt
python -m pip install -r requirements/quantization.txt

python tools/register_notebook_runtime.py
python -m pip check
python tools/environment_preflight.py --profile Q-CUDA-MECHANISM

python -m ipykernel install --user \
  --name llm_quant_cu128 \
  --display-name "Python (llm_quant_cu128)"
python -m jupyter lab
```

`register_notebook_runtime.py` writes a `.pth` file containing only this repository's path into the current environment, so that VS Code can also import `tools` when it starts the Kernel from the Notebook's directory. After registration, the Kernel must be restarted. In the Notebook, choose `Python (llm_quant_cu128)` and use `sys.executable` to confirm that the interpreter is in that Conda environment. Only when `pip check` reports no conflicts and the Profile pre-check returns `status=ok` should `RUN_MODE` be changed to `real_gpu`.

### Subsequent Re-testing

```bash
conda activate llm_quant_cu128
python tools/register_notebook_runtime.py --check
python tools/environment_preflight.py --profile Q-CUDA-MECHANISM
python -m jupyter lab
```

An environment with the same name created before 2026-10-06 may lack quantization dependencies or the repository runtime registration added later. Re-run `python -m pip install -r requirements/quantization.txt` and `python tools/register_notebook_runtime.py`, restart the Kernel, and then run `pip check` and the Profile pre-check; do not install a same-name placeholder package separately from PyPI.

<a id="q-qlora-quickstart"></a>

## Q-QLORA: Low-Bit Training Environment

26 and 65 use an independent QLoRA environment. Do not append bitsandbytes to `Q-CUDA-MECHANISM`, and do not mix it with the Serving backend.

### First Creation

```bash
conda create -n llm_qlora_cu128 python=3.12 -y
conda activate llm_qlora_cu128

python -m pip install --upgrade pip
python -m pip install -r requirements/torch-cu128.txt --extra-index-url https://pypi.org/simple
python -m pip install -r requirements/qlora.txt \
  -c requirements/qlora-cu128-constraints.txt

python -m pip check
python tools/environment_preflight.py --profile Q-QLORA

python -m ipykernel install --user \
  --name llm_qlora_cu128 \
  --display-name "Python (llm_qlora_cu128)"
python -m jupyter lab
```

### Subsequent Re-testing

```bash
conda activate llm_qlora_cu128
python tools/environment_preflight.py --profile Q-QLORA
python -m jupyter lab
```

<a id="q-vllm-quickstart"></a>

## INF-VLLM-011-CU128: Quantized Serving Environment

67, 82, and 83 use this Profile to complete artifact loading, real requests, and the Serving profile. 82 uses the local candidate bundle already generated by 40; a new environment must first run 40 in `Q-CUDA-MECHANISM`, and then fill that run's label into 82. vLLM provides its own matching PyTorch, xFormers, and compressed-tensors; do not install `torch-cu128.txt` first, and do not append LLM Compressor, torchao, HQQ, or SGLang to that environment.

### One-Click Creation (Recommended)

```bash
python tools/install_environment_profile.py \
  --profile INF-VLLM-011-CU128 \
  --env-name llm_vllm_cu128

conda activate llm_vllm_cu128
python -m jupyter lab
```

### Manual Creation

```bash
conda create -n llm_vllm_cu128 python=3.12 -y
conda activate llm_vllm_cu128

python -m pip install --upgrade pip
python -m pip install -r requirements/inference-vllm.txt
python tools/register_notebook_runtime.py
python -m pip check
python tools/environment_preflight.py --profile INF-VLLM-011-CU128

python -m ipykernel install --user \
  --name llm_vllm_cu128 \
  --display-name "Python (llm_vllm_cu128)"
python -m jupyter lab
```

For the first verification, first make sure 40 has generated and accepted the candidate bundle, then run 82. Only when the loader result is `loaded`, the round-trip output is non-empty, and the candidate-bundle hash passes should the stable reference be handed to 67; do not assume vLLM compatibility merely because Transformers can read the artifact.

## Common Exception Entry Points

| Symptom | Resolution entry |
|:---|:---|
| `pip check` reports a cross-environment dependency conflict | Stop the experiment and rebuild an independent environment using the corresponding requirements and constraints |
| The Notebook uses the wrong interpreter | Reselect the ipykernel registered on this page and check `sys.executable` |
| The Notebook reports `No module named 'tools'` | Run `python tools/register_notebook_runtime.py` from the repository root, then restart the current Kernel |
| ROS, system Python, or user-directory contamination | See [environment isolation troubleshooting](../../docs/gpu_environment_assets.md#environment-isolation-troubleshooting) |
| Hugging Face downloads fail under a SOCKS proxy | Reinstall the corresponding requirements; do not record proxy addresses or credentials in the Notebook |
| CUDA, compute-capability, or low-precision path pre-check fails | Keep `RUN_MODE=dry_run`, write the failure status into the results, and do not bypass the hardware gate |
