# End-to-End Performance Optimization and Regression Delivery Project

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/05_Integrated_Projects_and_Decisions/03_Performance_Optimization_Delivery/Performance_Optimization_Delivery_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

This project measures a baseline, optimization candidates, and combinations around a fixed single-GPU training workload, and checks regression risk. The results of 73–76 serve only as background reference and are not admission conditions.
## Project Execution

### 1. Configure this run

This project fixes the model snapshot, input shape, candidate matrix, and decision thresholds. All four stages use `PERF-CUDA-MECHANISM`; run `contract_check`, `prepare`, `measure`, and `close` in order, and only `measure` loads the model and trains.

```python
RUN_LABEL = "replace_with_unique_label"  # Fill in a new result label for each round
RUN_STAGE = "contract_check"  # contract_check, prepare, measure, close

```

### 2. Check the environment and inputs

`prepare` checks the local model snapshot, CUDA, BF16, and memory headroom, and runs a small device probe; the model is read only from the repository cache, and when files are missing it stops and does not download.

```python
from pathlib import Path
import subprocess
import sys
import yaml

from tools.project_runtime import resolve_project_root
from tools.performance_delivery_runtime import review_delivery, save_json_record_once
from tools.performance_delivery_benchmark import (
    build_review_config, check_model_assets, preflight, run_benchmark,
    validate_project_protocol,
)

if RUN_STAGE not in {"contract_check", "prepare", "measure", "close"}:
    raise ValueError(f"未知 RUN_STAGE：{RUN_STAGE}")
if RUN_STAGE in {"measure", "close"} and RUN_LABEL == "replace_with_unique_label":
    raise ValueError("请先设置本次唯一 RUN_LABEL。")
PROJECT_ROOT = resolve_project_root()
PROJECT_DIR = PROJECT_ROOT / "05_Integrated_Projects_and_Decisions/03_Performance_Optimization_Delivery"
PROTOCOL = yaml.safe_load((PROJECT_DIR / "project_config.example.yaml").read_text(encoding="utf-8"))
protocol_errors = validate_project_protocol(PROTOCOL)
if protocol_errors:
    raise ValueError("固定实验协议未通过检查：" + "; ".join(protocol_errors))
ASSET_CHECK = check_model_assets(PROJECT_ROOT)
print({"stage": RUN_STAGE, "model_assets": ASSET_CHECK, "gpu_measurement_started": False})

if RUN_STAGE == 'prepare':
    import torch
    subprocess.run([sys.executable, str(PROJECT_ROOT / 'tools/environment_preflight.py'), '--profile', 'PERF-CUDA-MECHANISM'], cwd=PROJECT_ROOT, check=True)
    PREFLIGHT = preflight(torch, PROJECT_ROOT)
    print(PREFLIGHT)
elif RUN_STAGE == 'contract_check':
    print({'protocol': 'passed', 'candidate_matrix': ['baseline', 'fused_adamw', 'activation_checkpoint', 'fused_checkpoint'], 'gpu_measurement_started': False})
```

### 3. Confirm candidates and comparison conditions

The baseline, fused AdamW, activation checkpointing, and the combination of the two use the same model snapshot and paired inputs. Before the experiment, fix the minimum full-step benefit, memory growth ceiling, loss difference, and repeat count; the combination condition is measured separately, and no assumption is made that benefits can be added.

| Metric | Pass condition | Interpretation scope |
|:---|:---|:---|
| Full training step time | Paired benefit of at least 5% | Do not substitute optimizer single-step time for the full training step |
| Peak memory | Growth relative to the baseline of at most 1% | Guards resource cost |
| Loss difference | Regression of at most 2%, with no non-finite values | Guards numerical quality |
| Repeats and combination | 3 paired repeats per condition; the combination is measured independently | The conclusion applies only to the fixed model, inputs, and device |
### 4. Run the measurement and save evidence

`measure` runs the full training step and saves the paired measurement records; measure only after `prepare` passes, and enter `close` after it finishes.

```python
if RUN_STAGE == 'measure':
    import torch
    from transformers import AutoModelForCausalLM
    CAPTURE_MANIFEST = run_benchmark(torch, AutoModelForCausalLM, PROJECT_ROOT, RUN_LABEL)
    print(CAPTURE_MANIFEST)
else:
    CAPTURE_MANIFEST = None
    print({'measurement_started': False, 'stage': RUN_STAGE})
```

### 5. Read and review the results

The decision compares only this project's paired measurements. The performance benefit, peak memory, loss, profiling records, and configuration fallback path must all have evidence; when an item is missing, keep `tune`, and when the workload or execution correctness does not match, reject the candidate.

```python
if RUN_STAGE == 'close':
    CONFIG = build_review_config(PROTOCOL, PROJECT_ROOT, RUN_LABEL)
    REVIEW_RECORD = review_delivery(CONFIG, PROJECT_ROOT)
    print({'decision': REVIEW_RECORD['decision'], 'decision_detail': REVIEW_RECORD['decision_detail']})
else:
    REVIEW_RECORD = None
    print('尚未进入 close 阶段。')
```

### 6. Form the decision and register it

Run the four stages in order inside the `PERF-CUDA-MECHANISM` kernel, and run the cells from the top each time `RUN_STAGE` changes. The measurement directory cannot be overwritten; to re-measure, use a new label. `close` performs no GPU computation.

```python
if RUN_STAGE == 'close':
    output_dir = PROJECT_ROOT / PROTOCOL['outputs']['directory'] / RUN_LABEL
    output_path = output_dir / 'decision.json'
    saved_path = save_json_record_once(output_path, REVIEW_RECORD)
    print({'result_path': str(saved_path), 'decision': REVIEW_RECORD['decision']})
else:
    print('本阶段未生成最终决策文件。')
```

## Related Reading

- [75 · Optimizer Execution Path Benchmark](../../02_PyTorch_Algorithms/75_Optimizer_Execution_Path_Benchmark.md): Understand the execution path of the fused optimizer candidate.
- [76 · Activation Checkpoint Offload Benchmark](../../02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.md): Understand the memory and throughput trade-off of the activation checkpointing candidate.