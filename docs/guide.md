# Usage Guide

This guide is for learners and experiment runners, and answers four questions in order: where to start, which environment to use, how to confirm that the environment is usable, and where results are stored.

## 1. Choose a Learning and Run Entry Point

| Goal | Default entry point | Environment requirement |
|:---|:---|:---|
| Read the tutorial | [Tutorial home](./index.md) or each Part's intro | Browser |
| Run the CPU exercises in Part 00–01 or Part 02 | The target Notebook | `BASE-CPU` |
| Run single-GPU training, quantization, architecture, or performance experiments | The corresponding topic Quickstart | Topic CUDA Profile |
| Run inference serving, quantized deployment, or multi-GPU experiments | The corresponding topic Quickstart | Standalone backend or distributed Profile |
| Re-check a project's real results | The project Notebook's experiment stage | An environment that passed preflight and a fixed workload |

Start from [Part 02](./02_PyTorch_Algorithms/intro.md) or the target topic, and go back to Part 00–01 only when a gap in concepts, hardware, or mathematics appears. Pages marked "CPU mainline" can complete the mechanism exercises first; for pages marked "CPU mainline, GPU optional" or pages that depend on a real backend, you must complete the environment preflight for the corresponding Profile before starting an experiment.

## 2. Run Basic CPU Exercises

### Use the Environment Already Provided by the Platform

Colab, ModelScope Notebook, and cloud images may already provide Python or CUDA PyTorch. Confirm the current Notebook Kernel first, and do not reinstall PyTorch first:

```bash
which python
python -c "import sys; print(sys.executable)"
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

When the current Kernel meets the target section's requirements, you can run directly; Conda only isolates dependencies and does not provide drivers or GPU capability.

<a id="base-cpu"></a>

### Install and Start BASE-CPU

The ordinary mechanism exercises, problems, and tests in Part 00–02 all use `BASE-CPU`. Run in the repository root:

```bash
python tools/install_environment_profile.py \
  --profile BASE-CPU \
  --env-name llm_algo_cpu
conda activate llm_algo_cpu
python -m jupyter lab
```

Select `Python (llm_algo_cpu)` in the Notebook. The installer completes dependency installation, Kernel registration, and environment preflight; `BASE-CPU` is not used for real GPU, Serving, quantization backend, or multi-GPU experiments.

The repository still keeps compatible entry points such as `environment.yml`, but new environments should prefer the Profile installer. When the platform cannot use Conda, you can reuse the existing Kernel or create a `venv` yourself, and make sure that Jupyter and dependency installation use the same Python.

## 3. Run Topic Experiments

Real training, GPU, Serving, and multi-GPU experiments create their environment from the corresponding topic Quickstart:

| Experiment direction | Installation and preflight entry point |
|:---|:---|
| Backpropagation and training mechanism | [Training Mechanism Experiment Quickstart](./topic_discussion/backpropagation_training_mechanism/quickstart.md) |
| Post-training optimization | [Post-Training Experiment Quickstart](./topic_discussion/post_training_optimization/quickstart.md) |
| Inference optimization and Serving | [Inference Optimization Experiment Quickstart](./topic_discussion/inference_optimization/quickstart.md) |
| Performance analysis and performance optimization | [Performance Analysis Experiment Quickstart](./topic_discussion/performance_analysis/quickstart.md) |
| Architecture mechanism | [Architecture Experiment Quickstart](./topic_discussion/llm_architecture_evolution/quickstart.md) |
| Quantization and compression | [Quantization Experiment Quickstart](./topic_discussion/quantization_compression/quickstart.md) |
| Communication and parallelism | [Communication and Parallelism Experiment Quickstart](./topic_discussion/communication_parallelism/quickstart.md) |
| Operators and deployment | [Operator Optimization Experiment Quickstart](./topic_discussion/operator_optimization/quickstart.md), [Deployment and Heterogeneous Experiment Quickstart](./topic_discussion/deployment_heterogeneous/quickstart.md) |

Do not mix different topic Profiles and standalone Serving backends. For Profile purposes, GPU thresholds, and isolation relationships, see the [Environment Asset Index](./gpu_environment_assets.md); exact dependencies are maintained by [`requirements/environment-profiles.json`](../requirements/environment-profiles.json).

## 4. Preflight, Run, and Find Results

The installer performs a preflight once when it creates an environment; before reusing an existing environment or starting a real experiment, run the preflight for the target Profile again in the repository root:

```bash
python tools/environment_preflight.py --profile <PROFILE_ID>
```

| Status | Meaning | Next step |
|:---|:---|:---|
| `ok` | The current configuration meets the target experiment's requirements | Continue loading the model or starting the backend |
| `warning` | The main path is runnable, but optional capabilities are missing | Use the degraded path as prompted or skip the extension |
| `blocked` | The current environment cannot safely execute the target experiment | Fix according to `next_actions` and preflight again |

After the preflight passes, run in the following order:

1. Start Jupyter from the repository root, and select the Kernel registered by the target Profile.
2. In the Notebook configuration cell, set the parameters that can be changed for this run, such as `RUN_LABEL`, run stage, model, and workload.
3. Execute in the Notebook's Step order, and do not skip environment checks and experiment admission conditions.
4. Check the result JSON, logs, and artifacts in `benchmarks/results/`; when an existing result is present, change to a unique `RUN_LABEL` and do not overwrite.

Results should record the runtime snapshot, configuration, status, failure reason, and evidence level. CPU ledgers, simulated results, and smoke tests cannot replace real GPU, backend, or multi-GPU evidence; for the common fields and evidence levels, see [Part 02 Result Assets and Evidence Contract](./part02_result_assets.md). For the dedicated checks for inference projects 66–70, see the [Inference Project Verification Checklist](./verification/inference_projects.md).

## Common Issues

| Symptom | Check first |
|:---|:---|
| The terminal can import packages, the Notebook cannot | Whether the current Kernel's `sys.executable` matches the environment |
| `nvidia-smi` is normal, but PyTorch cannot see the GPU | Whether the PyTorch wheel includes CUDA, and whether the driver is compatible |
| Environment conflict after installing a new package | Whether different topic Profiles or standalone Serving backends were mixed |
| The project cannot find the repository root | Whether Jupyter was started from the repository root, or whether the project root was set as the Notebook prompts |
| The result file already exists | Whether a unique `RUN_LABEL` was used for this run |

For environment isolation issues, continue to the [troubleshooting entry in the Environment Asset Index](./gpu_environment_assets.md#environment-isolation-troubleshooting). CNB, Docker, and cloud GPUs are only runtime carriers for Profiles, and still follow the same preflight and result rules.

## Related Documentation

- [Environment Asset Index](./gpu_environment_assets.md): Profile purposes, isolation relationships, and runtime asset entry points.
- [Contributing Guide](./contributing.md): contributing content, code, and tests.
- [Maintenance and Release Handbook](./maintenance.md): source sync, unified validation, migration, and release.
