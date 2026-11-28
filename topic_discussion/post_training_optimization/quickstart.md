# Post-Training Optimization Experiment Quickstart

This page is used to choose, create, resume, and check post-training experiment environments. For models, data, workloads, and result status, see the [experiment assets table](./experiment_assets.md); for the version constraints and isolation relationships of the Profiles, see the [environment asset index](../../docs/gpu_environment_assets.md). All commands below are run from the repository root.

## 1. Choose an Environment

| Profile | Environment | Usage scenario | Runtime conditions |
|:---|:---|:---|:---|
| `PT-CPU` | `llm_pt_cpu` | Framework conformance checks for 13–18, 30–33, 50–51, the related `PT-*`, and DISTILL-OPD | CPU |
| `PT-SFT-CUDA` | `llm_pt_sft_cu128` | SFT, LoRA, long context, and parameter adaptation; the full Part 05 · 02 MiniMind flow | A single CUDA GPU with at least 8 GiB; MiniMind additionally runs a project VRAM probe |
| `PT-RL-CUDA` | `llm_pt_rl_cu128` | Reward models, DPO, GRPO, and reward signals | A single CUDA GPU with at least 8 GiB |
| `PT-VERL-CUDA` | Upstream uv lock environment | Trajectory lifecycle and generation–update system mechanisms | A single CUDA GPU with at least 10 GiB; the driver supports CUDA 13.0 |
| `PT-DISTILL-CUDA` | `llm_pt_distill_cu128` | Fixed-trajectory KD and online distillation | A single CUDA GPU with at least 10 GiB |
| `PT-DELIVERY-CUDA` | `llm_pt_delivery_cu128` | Compatibility environment for the historical frozen-retest candidate plan; the current MiniMind project uses `PT-SFT-CUDA` | A single CUDA GPU with at least 8 GiB |
| [`Q-QLORA`](../quantization_compression/quickstart.md#q-qlora-quickstart) | Maintained by the quantization topic | QLoRA and low-bit training | Uses an independent quantization environment |

The six `PT-*` Profiles are isolated from one another. The installer chooses a Conda environment or the upstream uv lock environment according to the Profile.

## 2. First Creation

After choosing an environment, copy the corresponding installer command. If the mirror currently used by pip is rate-limited or returns a `.whl.metadata` 404, you can first set the download parameters below in the current terminal; switching the source does not guarantee network speed. The PyTorch wheel source is still fixed by the requirements, and the uv lock environment of `PT-VERL-CUDA` follows the upstream lock file; the source is not switched by these pip variables.

```bash
export PIP_INDEX_URL=https://pypi.org/simple
export PIP_DEFAULT_TIMEOUT=120
export PIP_RETRIES=8
```

The installer creates and pre-checks the registered environment. Conda Profiles also register a Jupyter Kernel; `PT-VERL-CUDA` is invoked by the Notebook through a separate process. To view the plan, add `--dry-run` to the end of the command; an existing environment is not modified by default.

<a id="pt-cpu-quickstart"></a>

### PT-CPU

Create the Conda environment used for post-training CPU mechanism exercises and framework conformance checks:

```bash
python tools/install_environment_profile.py \
  --profile PT-CPU \
  --env-name llm_pt_cpu
```

<a id="pt-sft-cuda-quickstart"></a>

### PT-SFT-CUDA

Create the Conda environment used for single-GPU SFT, LoRA, and long context as well as the [Part 05 · 02 MiniMind project](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/index.md); MiniMind's native SFT, LoRA, DPO, and evaluation all run in this environment:

```bash
python tools/install_environment_profile.py \
  --profile PT-SFT-CUDA \
  --env-name llm_pt_sft_cu128
```

<a id="pt-rl-cuda-quickstart"></a>

### PT-RL-CUDA

Create the Conda environment used for single-GPU reward-model, reward-signal, DPO, and GRPO experiments:

```bash
python tools/install_environment_profile.py \
  --profile PT-RL-CUDA \
  --env-name llm_pt_rl_cu128
```

<a id="pt-verl-cuda-quickstart"></a>

### PT-VERL-CUDA

`PT-VERL-CUDA` uses an independent uv lock environment, where Torch, vLLM, and Ray are constrained together by the upstream lock file. The installer checks the fixed commit, dependencies, and GPU; the Notebook invokes it through a separate subprocess, so no Jupyter Kernel needs to be registered. The registered NumPy metadata exception is reported separately, and the dependency check must still report that exception and any other conflicts.

A controlled update in this environment uses the fixed arithmetic trajectory registered in the repository; for the model cache, input preparation, and historical GSM8K screening, see the [experiment assets table](./experiment_assets.md#结果版本与复现). Use the command below to create the environment:

```bash
python tools/install_environment_profile.py \
  --profile PT-VERL-CUDA \
  --target ~/verl-v0.9.1
```

<a id="pt-distill-cuda-quickstart"></a>

### PT-DISTILL-CUDA

Create the Conda environment used for fixed-trajectory and student on-policy distillation experiments:

```bash
python tools/install_environment_profile.py \
  --profile PT-DISTILL-CUDA \
  --env-name llm_pt_distill_cu128
```

<a id="pt-delivery-cuda-quickstart"></a>

### PT-DELIVERY-CUDA

This Profile is kept for the historical frozen-retest candidate plan; the current [Part 05 · 02 MiniMind project](../../05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/index.md) uses `PT-SFT-CUDA` and does not need this environment created separately. Use the following command only when reproducing a historical plan that explicitly requires this Profile:

```bash
python tools/install_environment_profile.py \
  --profile PT-DELIVERY-CUDA \
  --env-name llm_pt_delivery_cu128
```

## 3. Resuming After Interruption and Re-entering

After a download or installation is interrupted, keep the existing environment, first fill in the current Profile and environment name from the table above, and then resume the installation:

```bash
PROFILE_ID=PT-CPU
ENV_NAME=llm_pt_cpu

export PIP_INDEX_URL=https://pypi.org/simple
export PIP_DEFAULT_TIMEOUT=120
export PIP_RETRIES=8

python tools/install_environment_profile.py \
  --profile "$PROFILE_ID" \
  --env-name "$ENV_NAME" \
  --reuse
```

`--reuse` is only for an environment already confirmed to belong to the same Profile. When the environment identity is unclear or `pip check` already reports conflicts, create the environment again under a new environment name.

Resuming `PT-VERL-CUDA` still uses the directory argument: `python tools/install_environment_profile.py --profile PT-VERL-CUDA --target ~/verl-v0.9.1 --reuse`. After installation is complete there is no need to resynchronize dependencies; to enter that environment, run `source ~/verl-v0.9.1/.venv/bin/activate`.

When the environment is already installed, there is no need to run the installer again:

```bash
ENV_NAME=llm_pt_cpu
PROFILE_ID=PT-CPU

conda activate "$ENV_NAME"
python tools/register_notebook_runtime.py --check
python -m pip check
python tools/environment_preflight.py --profile "$PROFILE_ID"
python -m jupyter lab
```

## 4. Manual Creation (Optional)

<details>
<summary>Create manually under the same Profile when the installer is unavailable</summary>

When the installer is unavailable, choose the dependency arguments from the table below and keep the same installation order as the Profile.

| Profile | Environment name | Dependency argument array |
|:---|:---|:---|
| `PT-CPU` | `llm_pt_cpu` | `(-r requirements/torch-cpu.txt -r requirements/reinforcement-learning.txt -c requirements/post-training-cpu-constraints.txt)` |
| `PT-SFT-CUDA` | `llm_pt_sft_cu128` | `(-r requirements/torch-cu128.txt -r requirements/fine-tuning.txt)` |
| `PT-RL-CUDA` | `llm_pt_rl_cu128` | `(-r requirements/torch-cu128.txt -r requirements/fine-tuning.txt -c requirements/post-training-cu128-constraints.txt)` |
| `PT-VERL-CUDA` | Upstream uv lock environment | Not applicable; fix the tag, commit, and extras according to [PT-VERL-CUDA](#pt-verl-cuda-quickstart) |
| `PT-DISTILL-CUDA` | `llm_pt_distill_cu128` | `(-r requirements/torch-cu128.txt -r requirements/distillation.txt -c requirements/distillation-cu128-constraints.txt)` |
| `PT-DELIVERY-CUDA` | `llm_pt_delivery_cu128` | `(-r requirements/torch-cu128.txt -r requirements/post-training-delivery.txt -c requirements/post-training-cu128-constraints.txt)` |

```bash
PROFILE_ID=PT-CPU
ENV_NAME=llm_pt_cpu
DEPENDENCY_ARGS=(-r requirements/torch-cpu.txt -r requirements/reinforcement-learning.txt -c requirements/post-training-cpu-constraints.txt)

export PIP_INDEX_URL=https://pypi.org/simple
export PIP_DEFAULT_TIMEOUT=120
export PIP_RETRIES=8

conda create -n "$ENV_NAME" python=3.12 -y
conda env config vars set -n "$ENV_NAME" PYTHONNOUSERSITE=1 PYTHONPATH=
conda activate "$ENV_NAME"
python -m pip install --upgrade pip
python -m pip install "${DEPENDENCY_ARGS[@]}"
python tools/register_notebook_runtime.py
python -m pip check
python tools/environment_preflight.py --profile "$PROFILE_ID"
python -m ipykernel install --user \
  --name "$ENV_NAME" \
  --display-name "Python ($ENV_NAME)"
```

The prompt about overriding `PYTHONPATH` after setting the environment isolation variables is expected behavior. After installation finishes, reactivate the environment before running the checks and registering the Kernel.

</details>

## 5. Verification and Common Issues

A Conda environment is usable only when the following conditions are all met; `PT-VERL-CUDA` is instead checked by the installer for the upstream commit, the locked dependencies, and the GPU, and is invoked by the Notebook through a separate subprocess, so no Kernel of the same name is needed. The registered lock-file metadata exception must be reported explicitly; the dependency check cannot be described as free of conflicts.

- `python -m pip check` reports no dependency conflicts;
- the Profile pre-check returns `status=ok`;
- `sys.executable` points to the selected Conda environment;
- JupyterLab uses a Kernel of the same name.

After `PT-CPU` is installed, the framework conformance checks can be run in batch:

```bash
conda activate llm_pt_cpu
python tools/test_framework_conformance.py \
  --all-part02 \
  --profile PT-CPU \
  --require-passed
```

| Symptom | Resolution |
|:---|:---|
| Download speed stays limited or the mirror returns 404 | Set the official `PIP_INDEX_URL`, timeout, and retry parameters in the current terminal, then run `--reuse` with the same Profile |
| The Notebook cannot import `tools` | Run `python tools/register_notebook_runtime.py` from the repository root, then restart the Kernel |
| `jupyter`, `ipykernel`, or a topic dependency is missing | The installation is not yet complete; run `--reuse` for the same Profile |
| `pip check` reports a cross-environment conflict | Stop using that environment and create it again under a new environment name |
| The CUDA or VRAM pre-check fails | Keep the safe default stage of the experiment, and check the driver, the CUDA build, and the workload on page 5.1 |
| Model or data download fails | Check the Hub, proxy, and cache; do not install dependencies temporarily or write credentials in the Notebook |
| The pre-check passes but the real stage runs out of VRAM | Adjust only the one workload item that the page allows to be overridden, and save results under a new `RUN_LABEL` |
