# Inference Optimization Experiment Quickstart

All commands below are run from the repository root. This page covers creating, restoring, and verifying environments; for model preparation, per-experiment serving parameters, and result state, see the [experiment asset table](./experiment_assets.md); for cross-topic isolation relationships, see the [environment asset index](../../docs/gpu_environment_assets.md).

## Choosing an environment

| Profile | Environment name | Applicable experiments and minimum conditions |
| --- | --- | --- |
| [BASE-CPU](../../docs/guide.md#base-cpu) | `llm_algo_cpu` | CPU problems on requests, routing, caching, budgets, and scheduling; installation reuses the usage guide |
| [INF-CUDA-MECHANISM](#inf-cuda-mechanism-quickstart) | `llm_inference_mechanism_cu128` | Single-GPU computation, MoE expert layers, generation budgets, and execution overlap; requires a GPU with a matching CUDA version |
| [INF-VLLM-011-CU128](#inf-vllm-quickstart) | `llm_vllm_cu128` | Real serving mechanisms, the Part 02 conventional serving baseline, and Part 05 serving projects |
| [INF-VLLM-SPEC025](#inf-vllm-spec025-quickstart) | `llm_vllm_spec025_cu129` | Speculative candidate selection for Part 02 · 68; first confirm the paired assets and the CUDA 12.9 driver gate |
| [INF-VLLM-MTP](#inf-vllm-mtp-quickstart) | `llm_vllm_mtp_cu129` | The standalone native MTP comparison for Part 02 · 35; does not cover candidate selection or historical serving environments |
| SGLang / communication and parallelism environments | Registered by the corresponding topic | Optional cross-backend or multi-GPU branches, see the [asset table](./experiment_assets.md#环境与实验入口); this page does not provide mixed-install commands |

Choose the environment that directly matches the experiment. The server and the client can use the same serving environment; whether the Notebook manages the service automatically or an external terminal is required is distinguished by the [specific experiment entry points](./experiment_assets.md#外部服务准备).

The teaching engines start from [nano-vLLM request tracing](./nano_vllm_request_walkthrough.md#request-entry) and, at the cache stage, add the [Mini-SGLang comparison](./mini_sglang_cache_scheduling.md#prefix-cache). The two standalone environments have not yet been registered and accepted; the installation entry points will be completed during the pre-experiment preparation stage, and the preparation status is listed in the [asset table](./experiment_assets.md#teaching-engine). For the Mini-SGLang low-precision branch, confirm the code identity and dependencies first; do not mix it directly into the mechanism or formal serving environments above.

## First creation

The installer completes the installation from the registered dependencies, the repository runtime registration, dependency checks, Profile pre-checks, and Kernel registration. Use a new environment name for the first run; to only view the plan, add `--dry-run` at the end of the corresponding command. The runtime registration writes the environment's import path, and the new state is used only after the Notebook restarts.

To increase the pip download timeout and retry count, prepend `PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=8` to the command; the download source can be specified temporarily with `PIP_INDEX_URL`, and omitting it next time restores the default behavior. These settings do not guarantee download speed, nor do they override the PyTorch or backend wheel sources pinned in requirements.

<a id="inf-cuda-mechanism-quickstart"></a>

### INF-CUDA-MECHANISM: single-GPU inference mechanism

Use Conda to create a standalone PyTorch / Transformers environment that provides the dependencies required by local computation and runtime experiments. The MoE expert layer does not require downloading a model; prepare other models and inputs according to the corresponding entries in the asset table. This environment is isolated from the vLLM and SGLang serving stacks.

```bash
python tools/install_environment_profile.py --profile INF-CUDA-MECHANISM --env-name llm_inference_mechanism_cu128
```

<a id="inf-vllm-quickstart"></a>

### INF-VLLM-011-CU128: serving baseline

Use Conda to create a serving environment; this Profile's dependencies provide a matching vLLM and PyTorch stack. Part 05 serving projects also use this environment; the Notebook and the serving process do not need two separate environments. The SGLang comparison is isolated separately.

```bash
PIP_INDEX_URL=https://pypi.org/simple python tools/install_environment_profile.py --profile INF-VLLM-011-CU128 --env-name llm_vllm_cu128
```

<a id="inf-vllm-spec025-quickstart"></a>

### INF-VLLM-SPEC025: speculative candidate selection

Use Conda to create the standalone selection environment for Part 02 · 68, installing the CUDA 12.9 backend wheels and constraints registered in the repository. It follows the CUDA 12.9 Update 1 Linux R575.57 or newer driver gate; pass the target-only baseline first, then open candidates according to the model assets, memory, and method support conditions. The exact dependency identity is determined by the Profile and the constraint files.

```bash
PIP_INDEX_URL=https://pypi.org/simple python tools/install_environment_profile.py --profile INF-VLLM-SPEC025 --env-name llm_vllm_spec025_cu129
```

<a id="inf-vllm-mtp-quickstart"></a>

### INF-VLLM-MTP: native MTP comparison

Use Conda to create the standalone environment for Part 02 · 35, installing the registered CUDA 12.9 dedicated wheels and following the driver gate above. Its purpose and dependency combination differ from SPEC025; the default PyPI build or another CUDA environment cannot replace this Profile. For the model configuration, historical failures, and re-measurement order, see the [native MTP entry](./experiment_assets.md#mtp-experiment).

```bash
PIP_INDEX_URL=https://pypi.org/simple python tools/install_environment_profile.py --profile INF-VLLM-MTP --env-name llm_vllm_mtp_cu129
```

## Resuming an interrupted install and re-entering

If the environment has not been created yet, rerun the corresponding creation command. If it has been created but a dependency download was interrupted, first activate the environment from the selection table and use the log to locate the corresponding requirements; keep the original installation order, constraints, and cache.

| Profile | Dependency resume order |
| --- | --- |
| INF-CUDA-MECHANISM | First `python -m pip install -r requirements/torch-cu128.txt`, then `python -m pip install -r requirements/inference-mechanism.txt` |
| INF-VLLM-011-CU128 | `python -m pip install -r requirements/inference-vllm.txt` |
| INF-VLLM-SPEC025 | `python -m pip install -r requirements/inference-vllm-spec025.txt` |
| INF-VLLM-MTP | `python -m pip install -r requirements/inference-vllm-mtp.txt` |

After resuming the dependencies, add `--reuse` to the original installer command to complete the runtime, pre-check, and Kernel. The mechanism environment is used as the example below; for serving branches, replace both the Profile and the environment name. Use `--reuse` only for an environment confirmed to belong to the same Profile; when the identity is unclear or a conflict already exists, use a new environment name.

```bash
python tools/install_environment_profile.py --profile INF-CUDA-MECHANISM --env-name llm_inference_mechanism_cu128 --reuse
```

If the installation is already complete, activate and check it directly; there is no need to reinstall. The mechanism environment is still used as the example below; other environments use the corresponding names and Profiles from the selection table:

```bash
conda activate llm_inference_mechanism_cu128
python tools/register_notebook_runtime.py --check
python -m pip check
python tools/environment_preflight.py --profile INF-CUDA-MECHANISM
python -m jupyter lab
```

## Manual creation (optional)

<details>
<summary>If the installer is unavailable, review the equivalent installation plan first</summary>

All four Profiles in this topic have their order generated by the installer from the registry and constraints. A separate manual installation chain has not yet been accepted on its own, so check the plan and fix the installer entry point first, rather than stitching together dependencies from different backends ad hoc. Verify the commands in the order of “base environment → requirements → runtime registration → dependency check → Profile pre-check → Kernel”:

```bash
python tools/install_environment_profile.py --profile INF-CUDA-MECHANISM --env-name llm_inference_mechanism_cu128 --dry-run
```

</details>

<a id="常见异常"></a>

## Verification and common issues

The completion gate is: the interpreter belongs to the selected environment, the runtime shows `registered=true`, `pip check` reports no conflicts, and the Profile pre-check shows `ready=true`. Select the corresponding Kernel in the Notebook before running experiments; a passing environment does not mean the experiment succeeded. Real serving also requires confirming the health check and configuration according to the asset table.

```bash
python -c "import sys; print(sys.executable)"
python tools/register_notebook_runtime.py --check
python -m pip check
python tools/environment_preflight.py --profile INF-CUDA-MECHANISM
```

| Symptom | Action |
| --- | --- |
| Conda warns that variables such as PYTHONPATH are being overridden | This is part of the Profile isolation settings; check whether the pre-check passes and do not restore the mixed-in external site-packages |
| The download is interrupted or too slow | Stop the current installation, keep the cache, and resume within the same Profile; run only one installation process |
| `pip check` reports a conflict or the pre-check fails | Keep the failure output and verify the Profile, constraints, interpreter, and isolation state; do not overwrite packages one by one from another backend |
| The Notebook cannot import `tools` | Run `python tools/register_notebook_runtime.py` from the repository root and restart the Kernel |
| The CUDA wheel or version does not match | Follow the registered Profile and constraints and stop the real experiment; do not treat another CUDA build as a substitute |
| Access to models or data is restricted | Check the cache, authentication, and network according to the asset entry; do not write tokens into the Notebook, and do not clear the existing cache |
| The backend starts but there are no paired results | A health check only proves availability; fix the inputs and configuration and complete both the baseline and candidate before judging performance |
