# Performance Optimization Experiment Quickstart

The commands below are run from the repository root and are used to create, restore, and check the experiment environment. For experiment inputs and results, see the [experiment assets table](./experiment_assets.md); for environment isolation requirements, see the [environment asset index](../../docs/gpu_environment_assets.md).

## 1. Choose an Environment

This project reuses `llm_perf_cu128` throughout, including the configuration checks and result close-out that do not call the GPU; there is no need to switch kernels. `PERF-DELIVERY` is still available on its own for scenarios that only review CPU results.

| Experiment | Environment entry | Runtime conditions |
|:---|:---|:---|
| Mechanism-page CPU exercises | [BASE-CPU installation and startup](../../docs/guide.md#base-cpu) | Choose dependencies according to the runtime environment notes on each page |
| PERF-INPUT, PERF-IO, PERF-CANDIDATE, PERF-COMPOSITION | [PERF-CUDA-MECHANISM](../performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart), environment name `llm_perf_cu128` | A single GPU with at least 8 GiB of memory, and the Profile pre-check passes |
| Part 05 Performance Optimization Delivery | [PERF-CUDA-MECHANISM](../performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart), environment name `llm_perf_cu128` | Shared by all stages of this project; `close` does not call the GPU |
| Re-measurement of training, inference service, quantization, or multi-GPU candidates | The original environment of the candidate experiment | Keep the target backend, hardware, and measurement conditions consistent |

## 2. First Creation

The creation, resume installation, and pre-check of the single-GPU mechanism environment uniformly use the [Performance Analysis Quickstart](../performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart). The commands below create the optional CPU delivery control environment; Part 05·03 does not need it. Adding `--dry-run` shows the installation plan and does not create an environment or run the pre-check.

### PERF-DELIVERY: Delivery Control Environment

<a id="perf-delivery-quickstart"></a>

`PERF-DELIVERY` uses an independent Conda environment, reads this project's paired measurement, profiling, and rollback records, and generates decisions; it does not require Part 02 to pass first and does not run GPU measurements.

```bash
python tools/install_environment_profile.py \
  --profile PERF-DELIVERY \
  --env-name llm_perf_delivery
```

## 3. Resuming After Interruption and Re-entering

Re-run the creation command when the environment has not yet been created. When it has already been created and is confirmed to belong to `PERF-DELIVERY`, use the command below to continue installing and complete the checks; `--reuse` modifies that environment and cannot be used for a mixed environment. For resuming the single-GPU mechanism environment, see the [Performance Analysis Quickstart](../performance_analysis/quickstart.md#_3-中断续装与重新进入).

```bash
python tools/install_environment_profile.py --profile PERF-DELIVERY --env-name llm_perf_delivery --reuse
```

Once installation is complete, activate the environment and start Jupyter, and in the Notebook select `Python (llm_perf_delivery)`. The `PYTHONPATH` override prompt that appears on activation is part of the isolation settings, and availability is determined by the pre-check result.

```bash
conda activate llm_perf_delivery
python tools/register_notebook_runtime.py --check
python tools/environment_preflight.py --profile PERF-DELIVERY
python -m jupyter lab
```

## 4. Manual Creation (Optional)

<details>
<summary>Create the delivery control environment when the installer is unavailable</summary>

The manual path uses the same dependency file as the Profile; start the Notebook only after the dependency check, Profile pre-check, and kernel registration are complete. The manual steps for the single-GPU mechanism environment are still in the [Performance Analysis Quickstart](../performance_analysis/quickstart.md#_4-手动创建-可选).

```bash
conda create -n llm_perf_delivery python=3.12 -y
conda activate llm_perf_delivery
conda env config vars set PYTHONNOUSERSITE=1 PYTHONPATH=
conda deactivate
conda activate llm_perf_delivery
python -m pip install --upgrade pip
python -m pip install -r requirements/performance-delivery.txt --timeout 120 --retries 8
python tools/register_notebook_runtime.py
python -m pip check
python tools/environment_preflight.py --profile PERF-DELIVERY
python -m ipykernel install --user \
  --name llm_perf_delivery --display-name "Python (llm_perf_delivery)"
```

</details>

## 5. Verification and Common Issues

First activate the target environment, then check dependencies, the Profile, and the interpreter. The checks below verify the delivery control environment; check the GPU measurement environment according to the [Performance Analysis Quickstart](../performance_analysis/quickstart.md#_5-验证与常见问题). The Notebook's `sys.executable` should point to the selected environment; after the environment pre-check passes, also run `prepare` in the project Notebook.

```bash
conda activate llm_perf_delivery
python -m pip check
python tools/register_notebook_runtime.py --check
python tools/environment_preflight.py --profile PERF-DELIVERY
python -c "import sys; print(sys.executable)"
```

| Symptom | Resolution |
|:---|:---|
| The control environment cannot find this project's results | Check the measurement manifest and paths for this `RUN_LABEL`; when measurements are missing, go back to `PERF-CUDA-MECHANISM` and run `measure` |
| Dependency conflict, or the Profile detects a backend that must not be installed | Create an independent control environment with a new environment name, and keep the original environment for troubleshooting |
| The Notebook cannot find `tools`, or the interpreter is wrong | Register the repository runtime in the target environment, select the corresponding kernel, and restart |
| Only CPU decision results exist | You can check the comparison conditions, conflicts, and rollback rules; GPU or service benefits must come from actual measurements |
| The candidate's original environment is unavailable | Record the failure reason and the missing measurements, and pause the adoption decision; re-measure after restoring the original environment |
