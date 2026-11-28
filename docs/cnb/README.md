# CNB Environment Notes (Legacy Image)

> The source of truth for the current CNB configuration has moved to `cnb/README.md`, `cnb/environment.yml`, `cnb/environment-gpu.yml`, and `.cnb.yml` at the repository root. This page preserves the design background of the old approach and should no longer serve as the basis for environment names, images, or validation scripts.

This directory is intended for a future unified CNB cloud teaching environment, with the goal of providing the project with a **more consistent, reproducible, GPU-friendly** runtime entry point.

Compared with public online Notebook platforms, the distinguishing feature of the CNB environment is not “temporarily providing a cloud notebook that runs”, but providing a teaching environment with a **fixed version combination**, minimizing software-stack differences between users.

---

## Role

The CNB environment mainly serves the following scenarios:

- Reducing the configuration cost caused by differences between local Linux / macOS / Windows
- Reducing the installation barrier caused by CUDA / Triton / compilation toolchains
- Providing a more stable and consistent environment for Part 3
- Providing a unified image for courses, bootcamps, or team collaboration

For this project, the role of the CNB environment can be understood as:

- **Root `environment.yml`**: the main entry point for local learning and ordinary development
- **Online Notebook platforms**: suitable for quick starts and lightweight trial runs
- **CNB environment**: suitable for unified environments, complete experiments, and stable reproduction

---

## Version Policy

The CNB environment is recommended to adopt a **fixed version combination** rather than describing only a vague capability boundary.

It is recommended to record and maintain the following information over the long term:

- Linux base image version
- Python version
- PyTorch version
- CUDA version
- Triton version
- Notebook-related dependency versions
- Test script execution conventions

### Current Documentation Principles

- **Public online platforms**: describe the capability boundary; do not hard-code a specific CUDA minor version
- **Local reference environment**: write recommended versions, for example Ubuntu 22.04
- **CNB teaching image**: write a fixed version combination

This is also the unified principle for the project's subsequent environment documentation.

---

## Recommended Base Combination (Placeholder Template)

The following content is a template that can be implemented in the future; for now it serves as a structural placeholder:

- **Linux base image**: Ubuntu 22.04
- **Python**: 3.10
- **PyTorch**: to be fixed
- **CUDA**: a fixed combination corresponding to 11.8 or 12.1
- **Triton**: a fixed version compatible with the current PyTorch / CUDA combination

> Note:
> The specific versions here should be fixed and validated when the CNB image is actually built. At the current stage, the policy is clarified first, and final version numbers are not fabricated in advance.

---

## Directory Layout

The following files are recommended to evolve gradually under the current directory:

- `cnb/README.md`
  - Explain the role, version policy, and usage of the CNB environment
- `cnb/environment.yml`
  - Serve as the conda entry point for the CNB environment, covering `base + dev + gpu` by default
- Platform configuration files that may be added in the future
  - Image description
  - Startup parameter description
  - Platform-specific configuration

---

## Differences from the Root Environment

### Root `environment.yml`
Suitable for:
- Local learners
- CPU-only users
- Ordinary developers
- Users who mainly study Parts 0-2

Characteristics:
- Lighter weight
- Targeted at local environments
- Does not include the heaviest GPU / Triton dependencies by default

### `cnb/environment.yml`
Suitable for:
- Learners who need a unified environment
- Users who need a GPU / Part 3 experience
- Course, bootcamp, and team collaboration scenarios

Characteristics:
- More complete
- Targeted at a unified cloud environment
- Includes more complete teaching dependencies by default

---

## Intended Usage (To Be Added Later)

Once the CNB approach is refined in the future, the following is recommended to be added here:

1. How to select or build a CNB image
2. How to start the notebook environment
3. How to enter the project directory
4. How to run the test scripts
5. How to distinguish the basic learning environment from the Part 3 environment

At the current stage, this part serves as a structural reservation.

---

## Current Status

The current directory and files have completed the first version of the structural skeleton:

- `cnb/README.md`
- `cnb/environment.yml`

The following will continue to be added according to the real CNB image plan:

- Fixed version list
- Platform usage instructions
- Startup flow
- Image build or selection method
- Coordination with local / online Notebook paths
