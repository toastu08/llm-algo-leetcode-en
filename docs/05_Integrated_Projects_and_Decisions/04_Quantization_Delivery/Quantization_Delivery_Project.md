# Quantization Delivery Project

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/05_Integrated_Projects_and_Decisions/04_Quantization_Delivery/Quantization_Delivery_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

This project uses a fixed calibration set to generate a GPTQ W4A16 model and then pairs it with the BF16 baseline under the same vLLM serving configuration and request workload. The project checks the holdout NLL, request correctness, serving latency, throughput, and memory, and finally decides whether the quantized artifact suits this set of deployment conditions.
## Project Execution

### 1. Configure this run

All stages use the same `RUN_LABEL`. Run `contract_check`, `prepare`, `quantize`, `serve`, and `close` in order; each stage performs only the work that corresponds to this project.

```python
RUN_LABEL = 'replace_with_unique_label'  # The unique label for this round's project evidence
RUN_STAGE = 'contract_check'  # contract_check, prepare, quantize, serve, or close
```

### 2. Check the environment and inputs

`prepare` and `quantize` use `Q-CUDA-MECHANISM`; `serve` uses the isolated `INF-VLLM-011-CU128`. For environment installation, see the [quantization environment notes](../../gpu_environment_assets.md#q-cuda-mechanism) and the [inference serving environment notes](../../gpu_environment_assets.md#inf-vllm-011-cu128). `prepare` downloads the model and data at the versions fixed in the configuration; the remaining checks do not automatically switch to other versions.

```python
from pathlib import Path
import json
import subprocess
import sys
import yaml

from tools.project_runtime import resolve_project_root
from tools.part05_quantization_delivery_runtime import validate_protocol

ALLOWED_STAGES = {'contract_check', 'prepare', 'quantize', 'serve', 'close'}
if RUN_STAGE not in ALLOWED_STAGES:
    raise ValueError(f'未知 RUN_STAGE：{RUN_STAGE}')
if RUN_STAGE != 'contract_check' and RUN_LABEL == 'replace_with_unique_label':
    raise ValueError('请先设置本轮唯一 RUN_LABEL。')
PROJECT_ROOT = resolve_project_root()
PROJECT_DIR = PROJECT_ROOT / '05_Integrated_Projects_and_Decisions/04_Quantization_Delivery'
PROTOCOL = yaml.safe_load((PROJECT_DIR / 'project_config.example.yaml').read_text(encoding='utf-8'))
protocol_errors = validate_protocol(PROTOCOL)
if protocol_errors:
    raise ValueError('项目协议检查失败：' + '; '.join(protocol_errors))
PROFILE = 'INF-VLLM-011-CU128' if RUN_STAGE == 'serve' else 'Q-CUDA-MECHANISM'
if RUN_STAGE in {'prepare', 'quantize', 'serve'}:
    completed = subprocess.run([sys.executable, 'tools/environment_preflight.py', '--profile', PROFILE], cwd=PROJECT_ROOT, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stdout + completed.stderr)
    ENVIRONMENT_REPORT = json.loads(completed.stdout)
    if not ENVIRONMENT_REPORT.get('ready'):
        raise RuntimeError('环境预检未通过：' + json.dumps(ENVIRONMENT_REPORT.get('reasons', []), ensure_ascii=False))
else:
    ENVIRONMENT_REPORT = None
print({'protocol': 'passed', 'stage': RUN_STAGE, 'profile': PROFILE if ENVIRONMENT_REPORT else None})
```

### 3. Confirm candidates and comparison conditions

The baseline and the candidate use the same model snapshot, vLLM version, generation parameters, and 20 fixed requests. In the quantization stage, the holdout set and the calibration set are kept separate; the serving stage checks the candidate model path and the quantization backend logs.

```python
print(json.dumps({'model': PROTOCOL['model'], 'quantization': PROTOCOL['quantization'], 'serving': PROTOCOL['serving']}, ensure_ascii=False, indent=2))
```

### 4. Run the project and save evidence

Each stage runs in the environment listed in Step 2. Keep the same `RUN_LABEL` after switching environments or restarting the kernel; stage artifacts are verified with the file manifest and SHA256.

```python
if RUN_STAGE == 'prepare':
    from datasets import load_dataset
    from tools import model_runtime
    from tools.part05_quantization_delivery_runtime import prepare_quantization_inputs
    PREPARED = prepare_quantization_inputs(protocol=PROTOCOL, project_root=PROJECT_ROOT, run_label=RUN_LABEL, model_runtime=model_runtime, load_dataset=load_dataset)
    print({'inputs_manifest': str(PREPARED)})
elif RUN_STAGE == 'quantize':
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from tools.part05_quantization_delivery_runtime import quantize_and_evaluate
    ARTIFACT_RECORD = quantize_and_evaluate(torch=torch, auto_model_class=AutoModelForCausalLM, tokenizer_class=AutoTokenizer, load_dataset=load_dataset, protocol=PROTOCOL, project_root=PROJECT_ROOT, run_label=RUN_LABEL)
    print({'artifact': ARTIFACT_RECORD['artifact_path'], 'nll_ratio_vs_bf16': ARTIFACT_RECORD['quality']['nll_ratio_vs_bf16']})
elif RUN_STAGE == 'serve':
    from tools.inference_project_runtime import run_backend_benchmark, start_optional_vllm, stop_optional_vllm
    from tools.part05_quantization_delivery_runtime import run_service_pair
    SERVICE_PAIR = run_service_pair(protocol=PROTOCOL, project_root=PROJECT_ROOT, run_label=RUN_LABEL, start_server=start_optional_vllm, stop_server=stop_optional_vllm, run_benchmark=run_backend_benchmark)
    print(SERVICE_PAIR)
else:
    print('当前阶段不生成或测量量化产物。')
```

### 5. Read and review the results

Check whether the input manifest, quantization records, and serving pairing files are complete; `close` verifies the artifact hashes, request IDs, and serving model path again. When evidence is missing, no delivery conclusion is generated.

```python
RUN_DIR = PROJECT_ROOT / PROTOCOL['outputs']['directory'] / RUN_LABEL
EVIDENCE_PATHS = [RUN_DIR / name for name in ('inputs.json', 'quantization.json', 'service_pair.json', 'service_bf16.json', 'service_gptq.json')]
EVIDENCE_STATUS = {path.name: path.is_file() for path in EVIDENCE_PATHS}
if RUN_STAGE == 'close' and not all(EVIDENCE_STATUS.values()):
    raise FileNotFoundError('阶段证据不齐：' + json.dumps(EVIDENCE_STATUS, ensure_ascii=False))
print(EVIDENCE_STATUS)
```

### 6. Form the decision and register it

The result is judged `accept` only when quality, the fixed requests, the quantization execution path, and the serving thresholds all pass; valid evidence that does not reach the targets is judged `tune`, and wrong identity or execution path is judged `reject`.

```python
if RUN_STAGE == 'close':
    from tools.part05_quantization_delivery_runtime import decide_quantization_delivery
    DECISION = decide_quantization_delivery(PROJECT_ROOT, RUN_LABEL, PROTOCOL)
    print(DECISION)
else:
    print('完成 prepare、quantize、serve 后，将 RUN_STAGE 设为 close。')
```

## Related Reading

- [40 · GPTQ and AWQ Weight Quantization](../../02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization.md): Understand GPTQ calibration and holdout evaluation.
- [67 · Quantized Inference and Deployment](../../02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.md): Understand vLLM loading and the serving comparison of quantized artifacts.