# Operator Optimization Experiment Quickstart

The commands below are run from the repository root and are used to create, restore, and check the environment. For experiment inputs and results, see the [experiment asset table](./experiment_assets.md); for isolation and cross-topic entry points, see the [environment asset index](../../docs/gpu_environment_assets.md). A Notebook should select an interpreter consistent with the target environment.

## Choosing an Environment

| Environment identity | Environment name or entry | Purpose and minimum conditions |
|:---|:---|:---|
| [Main GPU environment](#triton-environment), managed by Conda YAML | `llm_algo_cnb_gpu` | Part 03 Triton, Part 04 native CUDA, and single-GPU Runtime; requires a compatible NVIDIA GPU, and native CUDA additionally checks the local toolchain |
| [BASE-CPU](../../docs/guide.md#base-cpu) | `llm_algo_cpu` | Part 01/02 CPU references and Part 04 standard-library derivations; no GPU required, and does not run Triton/CUDA kernels |
| On demand: `INF-CUDA-MECHANISM` | [Inference mechanism environment](../inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart) | Part 02 · 20 attention measurement; do not install it additionally for Part 03 Triton exercises |
| On demand: `PERF-CUDA-MECHANISM` | [Performance mechanism environment](../performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart) | PERF-ROOFLINE, Part 05 · 05; if the environment already exists, it can also run a compatible Part 04 single-GPU Runtime |
| On demand: `PAR-CPU` | [Communication CPU environment](../communication_parallelism/quickstart.md#par-cpu-quickstart) | Part 04 · 13 CPU/Gloo collective communication; if the main environment supports Gloo and passes that page's tests, it can be reused without creating another |
| On demand: separate DeepSpeed environment | An existing compatible environment; the dependencies of [PAR-CUDA-MECHANISM](../communication_parallelism/quickstart.md#par-cuda-mechanism-quickstart) can be reused | Part 04 · 16 optional configuration parsing; this item does not require two GPUs and does not mean a dual-GPU Profile pre-check passed |

To study the Part 03 and Part 04 single-GPU main line, prepare the main GPU environment first; the CPU exercises can also run in it, so there is no need to create another environment for the same purpose. The `nvcc`, host compiler, and headers required by native CUDA are additional toolchain conditions, not another Python environment. Part 04 · 10/11/12/17 only call CUDA PyTorch and do not require a local `nvcc`; the standard-library questions in 16 do not require DeepSpeed.

The on-demand branches in the table are selected only when entering the corresponding experiment, and not all of them need to be created; for specific inputs and states, see the [experiment asset table](./experiment_assets.md#环境与实验入口). Multi-GPU communication is selected separately according to the hardware and backend conditions of the communication topic; when DeepSpeed is needed, use a separate compatible environment and do not mix it temporarily into the performance, inference serving, or Triton main environment.

## First Creation

<a id="triton-environment"></a>

The main GPU environment uses `cnb/environment-gpu.yml` and is managed by Conda YAML; it is not a separately registered environment Profile. It provides base packages, development tools, and CUDA PyTorch/Triton, shared by the Part 03 and Part 04 single-GPU main lines. The timeout and retry settings apply only to the current command and cannot guarantee download speed; the PyTorch source is still determined by the dependency file.

```bash
PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=8 \
  conda env create -f cnb/environment-gpu.yml
```

After creation, register the repository import path and the Jupyter kernel. In Notebook or VSCode, select `Python (llm_algo_cnb_gpu)`; an already open old Kernel must be restarted, and registration does not mean the pre-check passed.

```bash
conda activate llm_algo_cnb_gpu
python tools/register_notebook_runtime.py
python -m ipykernel install --user \
  --name llm_algo_cnb_gpu \
  --display-name "Python (llm_algo_cnb_gpu)"
```

## Resuming an Interrupted Install and Re-entering

If the environment has not been created yet, run the creation command again. If Conda has already created it but pip was interrupted, confirm the environment name and source, then resume the install with the same YAML; do not add `--prune`, and do not clear the download cache or overwrite other backend environments. If the identity is unclear or packages are mixed, check the dependencies first instead of guessing and fixing package by package.

```bash
PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=8 \
  conda env update -n llm_algo_cnb_gpu -f cnb/environment-gpu.yml
conda activate llm_algo_cnb_gpu
python tools/register_notebook_runtime.py
python -m ipykernel install --user \
  --name llm_algo_cnb_gpu --display-name "Python (llm_algo_cnb_gpu)"
```

Day-to-day re-entry only activates the environment, checks the interpreter and dependencies, and starts Jupyter; it does not reinstall the whole environment. For GPU and toolchain checks, see “Verification and Common Issues”.

```bash
conda activate llm_algo_cnb_gpu
python -c "import sys; print(sys.executable)"
python tools/register_notebook_runtime.py --check
python -m pip check
python -m jupyter lab
```

## Manual Creation (Optional)

<details>
<summary>Equivalent operations when the YAML creation flow is unavailable</summary>

The manual path follows the YAML's Python version and three-layer requirements and does not choose another PyTorch combination; the download source is kept by the dependency files. If the environment has been created and only pip was interrupted, prefer the resume path above.

```bash
conda create -n llm_algo_cnb_gpu -c conda-forge python=3.10 pip -y
conda activate llm_algo_cnb_gpu
python -m pip install -r requirements/base.txt -r requirements/dev.txt \
  -r requirements/gpu.txt --timeout 120 --retries 8
python tools/register_notebook_runtime.py
python -m pip check
python -m ipykernel install --user \
  --name llm_algo_cnb_gpu --display-name "Python (llm_algo_cnb_gpu)"
```

</details>

## Verification and Common Issues

<a id="verification"></a>

First check the repository runtime, dependencies, and device of the main GPU environment. `validate_cnb_gpu.sh` checks PyTorch/Triton imports and GPU visibility and runs PyTorch GPU computation; it is not a complete pre-check for a registered Profile, does not compile the teaching Triton kernels, and does not check the native CUDA C++ toolchain.

```bash
conda activate llm_algo_cnb_gpu
python tools/register_notebook_runtime.py --check
python -m pip check
bash tools/validate_cnb_gpu.sh
```

Then use actual Triton exercises to verify the answers and the expected failures of unfinished questions. Choose the experiment order and evidence scope according to the [experiment asset table](./experiment_assets.md).

```bash
python tools/test_notebook_answers.py \
  03_Triton_Kernels/01_Triton_Vector_Addition.ipynb \
  --mode both --strict-question-failure
```

<a id="原生cuda工具链"></a>

### Native CUDA Toolchain

The native CUDA C++ pages additionally check the Toolkit, compiler, and device capabilities in the same Python environment. The commands below only show that the tools can be located; actual compilation and numerical passing are confirmed by the target Notebook; a missing tool or a compilation error cannot be recorded as a pass, nor classified as “skipped due to no GPU”.

The first compilation of a CUDA extension may exceed the default test time limit; you can add `--timeout 180` at the end of the same test command; this only extends the subprocess wait time and does not skip compilation, numerical, or question gate checks.

```bash
nvcc --version
c++ --version
python -c "from torch.utils.cpp_extension import CUDA_HOME; print(CUDA_HOME)"
```

<a id="zero-config-check"></a>

### Part 04 · 16 Configuration Parsing Check

After activating the selected separate DeepSpeed environment, run the strict verification command below. It only parses the configuration and does not start a model, optimizer, or communication process; `--require-passed` treats a skip due to missing dependencies as not passed. For the framework parsing state, see the [section 16 asset entry](./experiment_assets.md#zero-config-evidence); a configuration pass is not a substitute for training validation.

```bash
python tools/test_framework_conformance.py \
  04_CUDA_and_System_Optimization/16_DeepSpeed_Zero_Config.ipynb \
  --require-passed
```

### Common Issues

| Symptom | What to check first | Action |
|:---|:---|:---|
| Missing package or interrupted installation | Whether the environment was created, and the dependency stage that failed | Resume the install with the same YAML, then complete registration and the pre-check; do not delete the environment by default |
| Download timeout | The actual download source, proxy, and connectivity | Extend the timeout of the current command and retry; do not globally switch the source or change the CUDA dependency combination |
| Terminal passes but Notebook fails | `sys.executable` and the selected Kernel | Switch to the target kernel and restart; do not continue installing in the wrong Kernel |
| A subdirectory cannot import `tools` | The repository runtime registration of the current interpreter | Re-register from the root directory, then restart the Kernel |
| GPU visible but tensor operations fail | The PyTorch build, GPU architecture, driver, and interpreter | Keep the original error and check compatibility |
| Triton or CUDA extension fails | Compilation logs, inputs, and GPU capabilities; for native extensions, also check the Toolkit and compiler | Locate the issue from the error, and record first compilation and steady-state execution separately |
| `SKIPPED` | Whether CUDA is available and whether the run prerequisites are met | Record it as not executed and rerun once the conditions are met; do not register it as a correctness pass |
