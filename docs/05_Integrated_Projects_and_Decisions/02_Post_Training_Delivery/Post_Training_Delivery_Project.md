# MiniMind Post-Training Project

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery/Post_Training_Delivery_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Starting from the MiniMind 64M pretrained weights, use fixed small-scale local data to compare full-parameter SFT with native LoRA, then continue DPO from the full-parameter SFT branch and evaluate it independently. The results describe only this task set and training budget; they do not represent general capability or a production release conclusion.
## Project Execution
### 1. Configure this run

Only change `RUN_LABEL` and `RUN_STAGE` above. Run `contract_check`, `prepare`, `probe`, `train`, and `close` in order. `probe` uses a short step of full-parameter SFT, LoRA, and DPO to check the peak memory of the training paths; if the probe does not pass, do not start full training.

```python
RUN_LABEL = "replace_with_unique_label"  # Fill in a new result label for each run
RUN_STAGE = "contract_check"  # contract_check, prepare, probe, train, close

```

### 2. Check the environment and inputs

`prepare`, `probe`, and `train` check the `PT-SFT-CUDA` profile; if the preflight fails, do not continue. MiniMind dependencies use the current profile; do not install the upstream full requirements again.

`prepare` clones the fixed-version source to `~/minimind-part05`, reuses from the Hugging Face cache or downloads `pretrain_768.pth`, and generates hashed exercise data inside the repository; it does not start training. If an existing source directory has a mismatched version, it stops and does not overwrite the directory contents.

```python
from pathlib import Path
import json
import sys
import subprocess
import yaml

from tools.project_runtime import resolve_project_root
from tools.minimind_post_training_runtime import (
    close_project, load_prepared, prepare_project, probe_training_memory, train_and_evaluate, validate_config, validate_training_evidence,
)

PROJECT_ROOT = resolve_project_root()
PROJECT_DIR = PROJECT_ROOT / "05_Integrated_Projects_and_Decisions/02_Post_Training_Delivery"
config = yaml.safe_load((PROJECT_DIR / "project_config.example.yaml").read_text(encoding="utf-8"))
config["run_label"] = RUN_LABEL
if RUN_STAGE not in {"contract_check", "prepare", "probe", "train", "close"}:
    raise ValueError(f"未知 RUN_STAGE：{RUN_STAGE}")
print({"run_label": RUN_LABEL, "run_stage": RUN_STAGE, "profile": config["environment_profile"]})

config_errors = validate_config(config, allow_placeholder=RUN_STAGE == "contract_check")
if config_errors:
    raise ValueError("项目配置错误：" + "; ".join(config_errors))
if RUN_STAGE in {"prepare", "probe", "train"}:
    completed = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "tools/environment_preflight.py"), "--profile", "PT-SFT-CUDA"],
        cwd=PROJECT_ROOT, check=False,
    )
    if completed.returncode:
        raise RuntimeError("PT-SFT-CUDA 环境预检失败")
print({"config_valid": True, "stage": RUN_STAGE})
```

### 3. Confirm the training branches and comparison conditions

Full-parameter SFT and native LoRA use the same base model and training budget; DPO continues from the full-parameter SFT branch. The training set and evaluation set are separate, and all three paths use the fixed inputs prepared in Step 2.

| Metric | Comparison purpose | Expected interpretation |
|:---|:---|:---|
| Held-out loss, task accuracy, preference win rate | Compare output quality across training branches | Do not assume LoRA or DPO must win; report sample counts and differences |
| Peak memory, stage duration | Determine whether the training chain can complete on the target device | LoRA is expected to reduce trainable parameters; actual memory and duration still depend on measurement |
| Parameter count, artifact size, SHA256 | Confirm branch artifacts and their provenance | Record the three training paths separately; do not substitute training loss for delivery evidence |
| Data digest, split, and duplicate information | Rule out evaluation leakage and input drift | Do not make paired comparisons when any source identity is inconsistent |

```python
if RUN_STAGE == "contract_check":
    print({"config": "passed", "next": "将 RUN_STAGE 改为 prepare"})
elif RUN_STAGE == "prepare":
    prepared = prepare_project(config, PROJECT_ROOT)
    print(prepared)
elif RUN_STAGE in {"probe", "train", "close"}:
    prepared = load_prepared(config, PROJECT_ROOT)
    print({"prepared": True, "data_counts": prepared["data_counts"], "split_disjoint": prepared["split_disjoint"]})
```

### 4. Run training and evaluation

`train` requires the short-step memory probe for full-parameter SFT, LoRA, and DPO under the same label to pass, then checks the currently available memory and runs the native MiniMind training scripts in order. Full-parameter SFT and rank-16 LoRA use the same data, epochs, batch size, and learning rate; DPO starts from the full-parameter SFT weights. It then measures held-out loss and preference win rate on independent samples and records model/adapter hashes, parameter counts, artifact sizes, and stage durations. If memory runs out, it stops and does not automatically shrink the configuration or retry.

```python
if RUN_STAGE == "probe":
    print(probe_training_memory(config, PROJECT_ROOT, prepared))
elif RUN_STAGE == "train":
    print(train_and_evaluate(config, PROJECT_ROOT, prepared))
else:
    print("此阶段不运行训练或评测")
```

### 5. Read and verify the experiment record

After training ends, check the fixed source and weight versions, the training/evaluation split, the three-stage logs, per-model metrics, and peak memory in the raw record. If any model or adapter artifact and its hash are missing, do not proceed to close-out.

```python
run_dir = PROJECT_ROOT / config["outputs"]["directory"] / RUN_LABEL
raw_path = run_dir / "raw_result.json"
if RUN_STAGE in {"close", "train"} and raw_path.is_file():
    raw_result = json.loads(raw_path.read_text(encoding="utf-8"))
    evidence_errors = validate_training_evidence(raw_result, config, PROJECT_ROOT)
    if evidence_errors:
        raise RuntimeError("实验记录不完整：" + "; ".join(evidence_errors))
    print({"evidence_status": "passed", "raw_result": str(raw_path), "models": list(raw_result["evaluation"])})
elif RUN_STAGE == "close":
    raise FileNotFoundError(f"先运行 RUN_STAGE='train'：{raw_path}")
else:
    print({"evidence_status": "not_run", "next": "train"})
```

### 6. Form the decision and register the result

`close` reads only the current raw record, verifies data isolation, model/adapter hashes, the held-out loss difference between full-parameter SFT and LoRA, the DPO preference win rate, and measured memory, and generates an `accept / tune / reject` report. Here, `accept` means only that this project's fixed small task passes the preset thresholds.

```python
if RUN_STAGE == "close":
    print(close_project(config, PROJECT_ROOT))
else:
    print("将 RUN_STAGE 设为 close 后生成报告")
```

## Related Reading

- [13 · SFT Training Loop](../../02_PyTorch_Algorithms/13_SFT_Training_Loop.md): Understand how supervised samples participate in parameter updates.
- [14 · LoRA](../../02_PyTorch_Algorithms/14_LoRA_Tutorial.md): Understand the difference between the full-parameter and adapter branches in this project.
- [17 · DPO](../../02_PyTorch_Algorithms/17_DPO_Loss_Tutorial.md): Understand how preference pairs form offline policy updates.