# Performance Analysis Experiment Quickstart

The commands below are run from the repository root. This page is used to create, restore, and check the experiment environment; for fixed inputs, result versions, and reproduction entry points, see the [experiment asset table](./experiment_assets.md); for cross-topic isolation relationships, see the [environment asset index](../../docs/gpu_environment_assets.md#perf-cuda-mechanism).

## 1. Choose an Environment

CPU exercises are used to recompute event dependencies, residency, and regression rules; actual device time and peaks are collected through a single-GPU environment. Nsight, service backends, and multi-GPU communication use their own tools or environments, and collected results are registered by source.

| Experiment | Environment entry | Runtime conditions |
|:---|:---|:---|
| Part 00 / 01 and mechanism-page CPU exercises | [BASE-CPU installation and startup](../../docs/guide.md#base-cpu) | Choose dependencies according to the runtime environment notes on each page |
| PERF-TRACE, PERF-MEMORY-TIMELINE, PERF-ROOFLINE, PERF-REGRESSION | `PERF-CUDA-MECHANISM`, environment name `llm_perf_cu128` | A single GPU with at least 8 GiB of memory, and the CUDA PyTorch and Profile pre-checks pass |
| Performance optimization crossover experiments such as PERF-INPUT and PERF-IO, and Part 05 · 03, 05 | Reuse the same `PERF-CUDA-MECHANISM` environment | Run with the fixed inputs and stage scopes of the project pages; project results are registered independently |
| Multi-GPU communication or inference service measurement | [Communication and Parallelism](../communication_parallelism/quickstart.md) / [Inference Optimization](../inference_optimization/quickstart.md) | Use the target backend and device conditions |

## 2. First Creation

<a id="perf-cuda-mechanism-quickstart"></a>

`PERF-CUDA-MECHANISM` uses an independent Conda environment. The installer installs CUDA PyTorch and the performance analysis dependencies in sequence, registers the repository runtime, runs the dependency and Profile checks, and registers a Jupyter kernel with the same name. Adding `--dry-run` to the command only lists the installation plan and does not create an environment or run the pre-check; if a download is interrupted, resume with the next section.

```bash
python tools/install_environment_profile.py \
  --profile PERF-CUDA-MECHANISM \
  --env-name llm_perf_cu128
```

## 3. Resuming After Interruption and Re-entering

<a id="_3-中断续装与重新进入"></a>

Re-run the command from the previous section when the environment has not yet been created. If it has already been created and is confirmed to belong to the same Profile, use the resume command below; `--reuse` continues installing dependencies and completes the subsequent checks, and cannot be used to repair an environment of unknown identity or one that has already been mixed.

```bash
python tools/install_environment_profile.py --profile PERF-CUDA-MECHANISM --env-name llm_perf_cu128 --reuse
```

Once installation is complete, you only need to activate, check, and start Jupyter. In the Notebook, select `Python (llm_perf_cu128)`; the `PYTHONPATH` override prompt that appears when reactivating is part of the isolation settings, and availability is determined by the pre-check result.

```bash
conda activate llm_perf_cu128
python tools/register_notebook_runtime.py --check
python tools/environment_preflight.py --profile PERF-CUDA-MECHANISM
python -m jupyter lab
```

## 4. Manual Creation (Optional)

<a id="_4-手动创建-可选"></a>

<details>
<summary>Equivalent operations when the installer is unavailable</summary>

The manual path keeps the same dependencies and installation order as the Profile; start the experiment only after the dependency check, environment pre-check, and kernel registration are all complete.

```bash
conda create -n llm_perf_cu128 python=3.12 -y
conda activate llm_perf_cu128
conda env config vars set PYTHONNOUSERSITE=1 PYTHONPATH=
conda deactivate
conda activate llm_perf_cu128
python -m pip install --upgrade pip
python -m pip install -r requirements/torch-cu128.txt --timeout 120 --retries 8
python -m pip install -r requirements/profiling.txt --timeout 120 --retries 8
python tools/register_notebook_runtime.py
python -m pip check
python tools/environment_preflight.py --profile PERF-CUDA-MECHANISM
python -m ipykernel install --user \
  --name llm_perf_cu128 --display-name "Python (llm_perf_cu128)"
```

</details>

## 5. Verification and Common Issues

<a id="_5-验证与常见问题"></a>

First activate the target environment, then run the checks below. In the Notebook, also verify `sys.executable`: it should point to `llm_perf_cu128`. After dependencies have no conflicts and the Profile pre-check returns `status=ok`, select the mechanism pages to run according to the [experiment asset table](./experiment_assets.md).

The Notebook's `RUN_MODE="dry_run"` is used to check experiment preparation page by page, and is a separate switch from the installer's `--dry-run`. Set it to `real_gpu` only when device data needs to be collected again, and use a new run label; reading existing JSON or traces does not require re-running the experiment.

```bash
conda activate llm_perf_cu128
python -m pip check
python tools/environment_preflight.py --profile PERF-CUDA-MECHANISM
python -c "import sys; print(sys.executable)"
```

| Symptom | Resolution |
|:---|:---|
| The Notebook cannot import `tools` | Run `python tools/register_notebook_runtime.py` from the repository root, then restart the Jupyter kernel |
| `pip check` reports a cross-environment conflict | Stop the experiment and re-run the one-click creation with a new environment name |
| The CUDA or PyTorch pre-check fails | Keep `RUN_MODE=dry_run`, and check driver and cu128 build compatibility |
| The results contain only environment information | Only the pre-check has been completed; continue checking the actual measurement runtime conditions described on the page |
| The execution trace is empty or lacks CUDA events | Check activity types, warmup, synchronization, and the number of formal sampling steps |
| Nsight or multi-GPU tools are unavailable | Keep the capability check failure, supplement the measurement with the corresponding tool, and then form a system-level or multi-GPU conclusion |
