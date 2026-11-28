# CNB Environment Guide

This directory holds the project's unified CNB cloud teaching environment. The role of CNB is not to replace local development, but to provide a more consistent, reproducible, and more GPU-friendly remote runtime entry point.

You can think of CNB as a containerized, unified cloud development and validation environment: it includes a Git repository workspace, platform-level pipelines, and online editing and running capabilities, and can attach GPU compute on demand.

## Positioning

- **GitHub**: the main source repository, responsible for the main text, exercises, guides, and official releases
- **Local environment**: suitable for day-to-day development, chapter editing, and Notebook validation
- **CNB environment**: suitable for unified images, cloud runs, and cross-platform reproduction

## How beginners should choose

If you are new to this project, choose an environment in the following order:

1. Start with the online site and the Chapter 0 / 1 guides.
2. If you are only doing introductory exercises, start with Colab or another online Notebook.
3. If you want to study Chapter 2 systematically, prefer a local conda environment.
   If you do not want to configure a local environment by hand, you can use CNB directly for Chapter 2 as a second choice.
4. If you are going to work on Chapter 3, switch to a local GPU or the CNB GPU entry point.
5. If you want to run the same environment as someone else, prefer CNB.

Default principles:

- **First be able to understand the content, then consider configuration**
- **First get it running on CPU, then consider GPU**
- **First validate Chapter 0 / 1 / 2, then handle Chapter 3 separately**

## Environment skeleton

- `cnb/environment.yml`: the CNB CPU-first Conda environment entry point
- `cnb/environment-gpu.yml`: the CNB GPU Conda environment entry point
- `environment.yml`: the local main entry environment

CNB uses two separate entry points: `.ide/Dockerfile` serves the CPU `vscode`, and `.ide/Dockerfile.gpu` serves the GPU `vscode-gpu`. The GPU image installs only user-space CUDA PyTorch and Triton; the actual GPU, driver, and available backend are still determined by the session preflight.

## Why `vscode` is needed

The project's CNB is not a CI container that only runs pipelines; it also needs to give readers an interactive workspace they can enter directly, run in directly, and debug in directly.

- `push` / `pull_request`: handles pipeline tasks such as validation, building, and automatic merging
- `vscode`: covers the interactive development environment readers get once they open it, and must be able to use basic toolchains such as Python, Notebook, PyTorch, and Triton directly

This way CNB can satisfy both kinds of needs at once:

1. Automated validation of repository changes
2. Interactive development and running for learners and maintainers

## Current status

- CNB already provides two image entry points: CPU `vscode` and GPU `vscode-gpu`.
- `main.push` runs only a CPU smoke test and does not count package imports as GPU validation.
- GPU sessions must run the preflight script; the GPU model, driver, PyTorch, CUDA, and Triton versions should be written into the runtime snapshot along with the formal results.
- No fixed image digest or lock file has been committed yet, and the version combination still needs to be frozen after the first real-machine validation.

## How to validate in CNB

Activate the project environment first, then validate chapter by chapter.

```bash
. /opt/conda/etc/profile.d/conda.sh
conda activate llm_algo_cnb_dev

python --version
python -m pip --version
python -c "import torch; print(torch.__version__)"
python tools/test_chapter0_1_notebooks.py
python tools/test_notebook_answers.py --all --dir 02_PyTorch_Algorithms --mode both
```

If the current CNB instance has no GPU, `nvidia-smi` may be unavailable and `torch.cuda.is_available()` may also be `False`. In that case, Chapter 3 can only validate the guide pages, links, and non-GPU paths; GPU results cannot be treated as a final pass.

## Chapter 3 GPU entry

Chapter 3 requires a separate GPU session and should not depend on this CPU interactive environment by default.

- CPU interactive environment: for Chapter 0 / 1 / 2
- GPU validation environment: for Chapter 3 kernel, memory, and communication validation
- Corresponding CNB entry name: `vscode-gpu`
- Conda environment name: `llm_algo_cnb_gpu`
- Unified preflight script: `bash tools/validate_cnb_gpu.sh`

If the current session allocated by the platform has no GPU, you can only treat it as the unified environment for Chapter 0 / 1 / 2, and must not treat Chapter 3 GPU results as final acceptance.

To create the Conda environment from the repository root, use:

```bash
conda env create -f cnb/environment.yml       # CPU-first
conda env create -f cnb/environment-gpu.yml   # GPU
```

## Applicable scenarios

- You want to reduce the configuration cost caused by differences between local systems
- You want to provide a more stable GPU / Triton experiment entry point for Chapter 3
- You want to provide a unified environment for courses, bootcamps, or team collaboration

## Notes

The specific images, startup method, and preflight conventions of CNB are maintained jointly by `.cnb.yml`, the files in this directory, and `docs/guide.md`; the environment profiles and runtime fields are registered in `docs/gpu_environment_assets.md`.
