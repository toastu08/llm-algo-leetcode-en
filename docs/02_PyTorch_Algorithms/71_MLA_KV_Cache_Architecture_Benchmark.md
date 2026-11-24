# 71. MLA KV Cache Architecture Benchmark | MLA 与 KV Cache 结构基准

**Difficulty:** Hard | **Environment:** CPU-first; GPU/backend optional | **Tags:** `inference optimization`, `MLA`, `KV Cache`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

MLA changes how attention history is saved and read during inference through a low-dimensional latent state. Under a fixed request workload, this project compares GQA and MLA in terms of the theoretical state ledger, backend compatibility, runtime cost, and quality evidence, and judges whether the MLA candidate is ready for further evaluation.

The CPU part implements the comparison contract, the state ledger, and the evidence gate; the real-environment part loads models and collects TTFT, per-token latency, throughput, peak memory, and failure records. The final artifact is a traceable architecture comparison record, not a speed conclusion drawn only from a theoretical compression ratio.
## Prerequisite Reading

First understand attention tensor shapes, KV Cache growth, and MLA's latent state before entering the architecture project.
- [04. Attention / MHA / GQA](./04_Attention_MHA_GQA.md)
- [ARCH-MLA. Multi-head Latent Attention](./ARCH-MLA_Multihead_Latent_Attention.md)
- [Part 01: 04. Attention Memory Optimization](../01_Hardware_Math_and_Systems/04_Attention_Memory_Optimization.md)
- [11. KV Cache and Memory Growth](../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.md)
### Step 1: From model assets to an architecture comparison record

The project takes two traceable model snapshots and one fixed request workload. It first verifies model identity, architecture family, training recipe, and the structural diff, then builds the state ledger and runs paired requests, and finally writes the structural differences, runtime metrics, failure records, and evidence level into one architecture comparison record. Only when the architecture family and training recipe are identical and the only declared change is the state representation does the result count as a controlled comparison; otherwise it can only be a cross-model observation.

| Stage | Input | Main operation | Output |
| --- | --- | --- | --- |
| Identity check | Model ID, immutable revision, architecture family, training recipe, structural config | Confirm the GQA and MLA representations and the source of the diff | Controlled candidate pair or observational candidate pair |
| Fixed comparison | Request set, generation cap, concurrency, repeat count | Keep request conditions identical and run the two candidates separately | Raw run records |
| Evidence summary | State ledger, quality and cost metrics, failure information | Distinguish theoretical values, measured values, and missing values | Architecture comparison record |
| Project decision | Evidence gates and resource limits | Reject failed candidates and flag evidence still to be filled in | `accept / tune / reject` |

![GQA and MLA architecture comparison project path](../public/02_PyTorch_Algorithms/71_mla_project_flow.svg)

### Step 2: Explain state capacity and runtime cost separately

The theoretical ledger answers how much state each token needs to save; the backend measurement answers the actual memory and time of that model on the current execution stack. Let the batch size be $B$, the sequence length be $L$, the number of layers be $N$, and the bytes per element be $s$. GQA saves two states, K and V, per layer, with a theoretical byte count of $2BLNH_{kv}D_hs$; the simplified MLA ledger used in this section saves a latent state and a positional component, with a theoretical byte count of $BLN(D_{latent}+D_{rope})s$. These formulas describe only the state representation and exclude the allocator, temporary tensors, and kernel workspace. Cross-model comparisons also include differences in width, weights, and operator implementations, so they can only serve as observational evidence, and not all runtime differences can be attributed to MLA.

| Evidence layer | Comparison object | What it can confirm | What it cannot imply |
| --- | --- | --- | --- |
| Structural config | KV heads, latent dimension, positional component, layer count | State representation and the theoretical growth relation | Actual allocator peak and execution speed |
| State ledger | Theoretical bytes under the same batch, length, and data type | The direction in which capacity changes with length | Whether a kernel hits, whether quality is preserved |
| Backend result | Latency, throughput, memory, and failures under fixed requests | Runtime behavior of the current model and execution stack | Causal benefit of a single structural variable |

![Correspondence between the theoretical ledger and backend evidence](../public/02_PyTorch_Algorithms/71_mla_evidence_layers.svg)

### Step 3: Use evidence gates to control the project state

A candidate must first load successfully and complete all requests; then the workload consistency, independent quality results, and measured peak memory are checked. A cross-model observation, even if it runs successfully, is kept as `tune` and cannot be upgraded to a structural causal conclusion; a failed run or unclear identity goes to `reject`, and only a controlled candidate that meets all gates reaches `accept`. Multiple `accept` candidates are chosen according to the project goal: compare peak memory first, then time per output token, and finally use the model ID so that ties are reproducible. This ordering expresses this project's capacity-first goal and does not mean every deployment should use the same order.

| Status | Trigger condition | Continue? | Next action |
| --- | --- | --- | --- |
| `pending` | No paired backend result yet | No | Complete the real execution and save the raw record |
| `reject` | Identity, workload, loading, or request execution failed | No | Fix the candidate or the runtime environment and re-measure |
| `tune` | The run succeeded but quality, peak memory, or execution-path evidence is missing | Yes | Fill in the missing evidence while keeping the same comparison conditions |
| `accept` | A comparable candidate passes the quality, capacity, and runtime gates | Yes | Hand it to the architecture audit project for aggregation |
### Step 4: Implement the comparison contract, the state ledger, and the evidence gate

The problem provides simplified inputs for model configs, request conditions, and run records. The learner must complete four judgments that change the project conclusion; field reading, result assembly, and error messages are provided by the skeleton.

| Task and purpose | Known conditions | Completion criteria | Test verification |
| --- | --- | --- | --- |
| TODO 1: Check the comparison contract | Two model identities, structural representations, and the workload | Distinguish observational comparisons from incomparable fields | Missing identity, changed request conditions |
| TODO 2: Build the state ledger | Normalized structural fields and request length | Obtain the theoretical state bytes of GQA and MLA separately | Illegal dimensions, length growth relation |
| TODO 3: Determine the evidence status | Paired runs, quality, memory, and capability records | Return all missing items and `reject/tune/accept` | Failed runs, missing evidence, complete evidence |
| TODO 4: Select the project conclusion | Gate results of one or more candidates | Rank only among qualified candidates by the goal | Empty candidates, unqualified candidates, and the ranking direction |

```python
from typing import Dict

```


```python
def validate_comparison_contract(baseline, candidate, baseline_workload, candidate_workload):
    """Verify the model identity, the representation type, and the paired workload."""
    issues = []
    required_identity = ('model_id', 'revision', 'representation')
    for role, model in (('baseline', baseline), ('candidate', candidate)):
        issues.extend(f'{role}.{key}' for key in required_identity if not model.get(key))
    comparable_fields = ('prompt_set_id', 'max_tokens', 'concurrency', 'warmup', 'repeats')
    mismatches = [key for key in comparable_fields if baseline_workload.get(key) != candidate_workload.get(key)]
    issues.extend(f'workload.{key}' for key in mismatches)
    # TODO 1: when the architecture family and training recipe are the same and the only declared change is the representation, it is a controlled comparison; otherwise it is observational.
    # comparison_mode = ???
    raise NotImplementedError('请先完成 TODO 1')


def build_state_ledger(model, workload):
    """Compute the theoretical state bytes of each candidate from the normalized structural fields."""
    dimensions = [workload['batch_size'], workload['sequence_length'], model['num_layers'], model['dtype_bytes']]
    if any(not isinstance(value, int) or value <= 0 for value in dimensions):
        raise ValueError('工作负载和公共结构维度必须是正整数')
    representation = model['representation']
    # TODO 2: GQA saves two states, K/V; MLA saves the latent state and the positional component.
    # bytes_per_token_layer = ???
    raise NotImplementedError('请先完成 TODO 2')


def qualify_architecture_evidence(record, limits):
    """Determine the project status from the run, comparability, quality, memory, and capability evidence."""
    failures = list(record.get('failures', []))
    missing = []
    if not record.get('workload_comparable', False):
        failures.append('workload_mismatch')
    if not record.get('backend_capability_observed', False):
        failures.append('backend_capability')
    for field in ('quality_score', 'peak_memory_mb'):
        if record.get(field) is None:
            missing.append(field)
    # TODO 3: a hard failure is reject; missing evidence or an observational comparison is tune; only complete evidence that passes the gates is accept.
    # status = ???
    raise NotImplementedError('请先完成 TODO 3')


def select_architecture_candidate(candidates):
    """Choose only among the accept candidates the option with acceptable quality, lower memory, and shorter TPOT."""
    accepted = [item for item in candidates if item['status'] == 'accept']
    if not accepted:
        return {'decision': 'tune' if candidates else 'reject', 'candidate': None}
    # TODO 4: sort by peak memory, TPOT, and model ID in that order to keep the result stable.
    # selected = ???
    raise NotImplementedError('请先完成 TODO 4')

```


```python
BASELINE_MODEL = {
    'model_id': 'toy-gqa', 'revision': 'gqa-commit', 'representation': 'gqa',
    'family_id': 'toy-family', 'training_recipe_id': 'recipe-v1',
    'num_layers': 2, 'num_kv_heads': 8, 'head_dim': 128, 'dtype_bytes': 2,
}
CANDIDATE_MODEL = {
    'model_id': 'toy-mla', 'revision': 'mla-commit', 'representation': 'mla',
    'family_id': 'toy-family', 'training_recipe_id': 'recipe-v1', 'changed_fields': ['representation'],
    'num_layers': 2, 'latent_dim': 512, 'rope_dim': 64, 'dtype_bytes': 2,
}
WORKLOAD = {
    'prompt_set_id': 'fixed-prompts-v1', 'batch_size': 1, 'sequence_length': 1024,
    'max_tokens': 64, 'concurrency': 1, 'warmup': 2, 'repeats': 5,
}
LIMITS = {'quality_min': 0.80, 'peak_memory_mb_max': 12000}

def test_comparison_contract():
    result = validate_comparison_contract(BASELINE_MODEL, CANDIDATE_MODEL, WORKLOAD, WORKLOAD)
    assert result == {'valid': True, 'issues': [], 'comparison_mode': 'controlled'}
    observational = validate_comparison_contract(BASELINE_MODEL, {**CANDIDATE_MODEL, 'training_recipe_id': 'other'}, WORKLOAD, WORKLOAD)
    assert observational['comparison_mode'] == 'observational'
    changed = {**WORKLOAD, 'max_tokens': 32}
    assert 'workload.max_tokens' in validate_comparison_contract(BASELINE_MODEL, CANDIDATE_MODEL, WORKLOAD, changed)['issues']

def test_state_ledger():
    gqa = build_state_ledger(BASELINE_MODEL, WORKLOAD)
    mla = build_state_ledger(CANDIDATE_MODEL, WORKLOAD)
    assert gqa['state_bytes'] == 8388608
    assert mla['state_bytes'] == 2359296
    assert build_state_ledger(CANDIDATE_MODEL, {**WORKLOAD, 'sequence_length': 2048})['state_bytes'] == 2 * mla['state_bytes']

def test_evidence_gate():
    complete = {
        'model_id': 'toy-mla', 'comparison_mode': 'controlled', 'workload_comparable': True,
        'backend_capability_observed': True, 'quality_score': 0.84,
        'peak_memory_mb': 6200, 'tpot_ms': 8.0, 'failures': [],
    }
    assert qualify_architecture_evidence(complete, LIMITS)['status'] == 'accept'
    assert qualify_architecture_evidence({**complete, 'quality_score': None}, LIMITS)['status'] == 'tune'
    assert qualify_architecture_evidence({**complete, 'failures': ['request_failed']}, LIMITS)['status'] == 'reject'

def test_candidate_selection():
    candidates = [
        {'model_id': 'a', 'status': 'accept', 'peak_memory_mb': 7000, 'tpot_ms': 7.0},
        {'model_id': 'b', 'status': 'accept', 'peak_memory_mb': 6000, 'tpot_ms': 8.0},
    ]
    assert select_architecture_candidate(candidates) == {'decision': 'accept', 'candidate': 'b'}
    assert select_architecture_candidate([]) == {'decision': 'reject', 'candidate': None}

test_comparison_contract()
test_state_ledger()
test_evidence_gate()
test_candidate_selection()
print('测试通过：比较契约、状态账本、证据门禁与候选决策相互一致。')

```

---
🛑 **STOP HERE** 🛑
First complete the CPU ledger, then view the reference answer.
---
## Reference Code and Analysis

### Code

```python
def validate_comparison_contract(baseline, candidate, baseline_workload, candidate_workload):
    """Verify the model identity, the representation type, and the paired workload."""
    issues = []
    required_identity = ('model_id', 'revision', 'representation')
    for role, model in (('baseline', baseline), ('candidate', candidate)):
        issues.extend(f'{role}.{key}' for key in required_identity if not model.get(key))
    comparable_fields = ('prompt_set_id', 'max_tokens', 'concurrency', 'warmup', 'repeats')
    mismatches = [key for key in comparable_fields if baseline_workload.get(key) != candidate_workload.get(key)]
    issues.extend(f'workload.{key}' for key in mismatches)
    same_family = bool(baseline.get('family_id')) and baseline.get('family_id') == candidate.get('family_id')
    same_recipe = bool(baseline.get('training_recipe_id')) and baseline.get('training_recipe_id') == candidate.get('training_recipe_id')
    representation_only = candidate.get('changed_fields') == ['representation']
    comparison_mode = 'controlled' if same_family and same_recipe and representation_only else 'observational'
    return {'valid': not issues, 'issues': issues, 'comparison_mode': comparison_mode}


def build_state_ledger(model, workload):
    """Compute the theoretical state bytes of each candidate from the normalized structural fields."""
    dimensions = [workload['batch_size'], workload['sequence_length'], model['num_layers'], model['dtype_bytes']]
    if any(not isinstance(value, int) or value <= 0 for value in dimensions):
        raise ValueError('工作负载和公共结构维度必须是正整数')
    representation = model['representation']
    if representation == 'gqa':
        specific = (model['num_kv_heads'], model['head_dim'])
        if any(not isinstance(value, int) or value <= 0 for value in specific):
            raise ValueError('GQA 结构维度必须是正整数')
        bytes_per_token_layer = 2 * model['num_kv_heads'] * model['head_dim'] * model['dtype_bytes']
    elif representation == 'mla':
        specific = (model['latent_dim'], model['rope_dim'])
        if any(not isinstance(value, int) or value <= 0 for value in specific):
            raise ValueError('MLA 结构维度必须是正整数')
        bytes_per_token_layer = (model['latent_dim'] + model['rope_dim']) * model['dtype_bytes']
    else:
        raise ValueError(f'不支持的状态表示：{representation}')
    state_bytes = workload['batch_size'] * workload['sequence_length'] * model['num_layers'] * bytes_per_token_layer
    return {'model_id': model['model_id'], 'representation': representation, 'state_bytes': state_bytes, 'evidence_level': 'cpu_theoretical_ledger'}


def qualify_architecture_evidence(record, limits):
    """Determine the project status from the run, comparability, quality, memory, and capability evidence."""
    failures = list(record.get('failures', []))
    missing = []
    if not record.get('workload_comparable', False):
        failures.append('workload_mismatch')
    if not record.get('backend_capability_observed', False):
        failures.append('backend_capability')
    for field in ('quality_score', 'peak_memory_mb'):
        if record.get(field) is None:
            missing.append(field)
    if failures:
        status = 'reject'
    elif missing or record.get('comparison_mode') != 'controlled':
        status = 'tune'
    elif record['quality_score'] < limits['quality_min'] or record['peak_memory_mb'] > limits['peak_memory_mb_max']:
        status = 'reject'
    else:
        status = 'accept'
    return {**record, 'status': status, 'gate_failures': failures, 'missing_evidence': missing}


def select_architecture_candidate(candidates):
    """Choose only among the accept candidates the option with acceptable quality, lower memory, and shorter TPOT."""
    accepted = [item for item in candidates if item['status'] == 'accept']
    if not accepted:
        return {'decision': 'tune' if candidates else 'reject', 'candidate': None}
    selected = min(accepted, key=lambda item: (item['peak_memory_mb'], item['tpot_ms'], item['model_id']))
    return {'decision': 'accept', 'candidate': selected['model_id']}

```


```python
test_comparison_contract()
test_state_ledger()
test_evidence_gate()
test_candidate_selection()

```

### Analysis

The problem separates structural facts, runtime evidence, and adoption judgments, avoiding the use of theoretical capacity in place of real backend results.

- **TODO 1 · Comparison contract:** Different model identities mean that weights and structural differences also enter the comparison, so it can only be marked observational; inconsistent workload fields directly destroy comparability. The tests cover both a normal cross-model comparison and a change in the generation cap.
- **TODO 2 · State ledger:** GQA is computed from the two Head states K/V, and MLA from the latent state and the positional component; both should grow linearly with batch, length, and layer count. The tests check the specific byte counts and the doubling relation in length.
- **TODO 3 · Evidence gate:** A load or request failure is a hard failure; missing quality or peak memory can only lead to a fill-in-evidence state; an observational comparison cannot be upgraded directly to an adoption conclusion. The tests cover complete, missing, and failed records.
- **TODO 4 · Candidate decision:** Only `accept` candidates enter the ranking; peak memory is compared first, then per-token latency, and the model ID keeps ties stable. The tests cover qualified candidates and the empty set.
### Step 5: Consuming mechanism evidence, asset admission, and an optional backend comparison

This section first consumes the controlled representation evidence already produced by the `ARCH-MLA` mechanism subsection, then checks whether the real GQA/MLA models are already cached, whether the structures match, and whether the weight size fits the current memory budget. The two services are started in sequence only when admission passes; their structures and weights differ, so the backend results are always an observational comparison, and not all differences can be attributed to the KV representation.

| CPU project model | Real-environment supplement | Final project artifact |
| --- | --- | --- |
| Comparison contract, theoretical state ledger, evidence gate, and candidate decision | Mechanism record, model snapshots, capacity admission; TTFT, TPOT, throughput, and device memory are collected only after admission passes | `ARCH-MLA-KV` architecture comparison record and an optional reference to the raw backend results |

#### 5.1 Environment, models, and result locations

The config keeps only the run label, the two models, the mechanism evidence, and the memory budget. By default, models are resolved only from the local cache, and large MLA weights are not downloaded just because the notebook runs. The GQA and MLA services start in sequence and are not required to be resident at the same time.

| Item | Fixed content | Purpose of the record |
| --- | --- | --- |
| Baseline | Local GQA model snapshot | Provide a runnable system reference |
| Candidate | Local MLA model snapshot | Verify the asset, capacity, and MLA capability |
| workload | prompt, output length, concurrency, warmup, repeat count | Keep the request scope identical |
| Evidence | Mechanism JSON + admission record + optional backend JSON | Separate mechanism facts, runnability, and cross-model observation |

```python
# 5.1: the only editable config. Only local assets are used by default; when admission fails, no service is started.
from pathlib import Path
import json
import sys

RUN_LABEL = 'rtx5070ti_mla_architecture_v1'
RUN_BACKEND_IF_ADMITTED = True
MLA_BASELINE_MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'  # GQA runtime reference, not a weight-matched baseline
MLA_CANDIDATE_MODEL = 'deepseek-ai/DeepSeek-V2-Lite'  # MLA candidate
MODEL_CACHE_RELATIVE = '02_PyTorch_Algorithms/model_cache'
MECHANISM_RESULT_RELATIVE = 'benchmarks/results/arch_mla_representation_rtx5070ti_mla_v3.json'
GPU_MEMORY_LIMIT_GB = 10.5  # Reserve about 1.5 GB for the desktop and the backend runtime.
MLA_DTYPE = 'bfloat16'
MLA_WORKLOAD = 'benchmarks/workloads/mla_architecture.jsonl'
MLA_BACKEND_WORKLOAD = {
    'num_prompts': 4, 'max_tokens': 64, 'temperature': 0.0,
    'concurrency': 1, 'warmup': 2, 'repeats': 3,
}
MLA_RESULT_DIR_RELATIVE = 'benchmarks/results/71_mla_kv_architecture'

```

#### 5.2 Pre-check of the mechanism, model assets, and capacity

The pre-check reads local files only: the mechanism result must come from `ARCH-MLA-REPRESENTATION-MECHANISM`, and the model snapshot must contain `config.json`. The weight file size is used only for conservative admission and does not pose as runtime peak memory; a missing candidate asset is registered as `asset_missing` and is not downloaded automatically.

```python
MLA_REPOSITORY_ROOT = next(
    (path for path in (Path.cwd(), *Path.cwd().parents) if (path / 'tools' / 'benchmark_inference_backend.py').is_file()),
    None,
)
if MLA_REPOSITORY_ROOT is None:
    raise RuntimeError('未找到 tools/benchmark_inference_backend.py，请从教程仓库中运行本节。')
if str(MLA_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(MLA_REPOSITORY_ROOT))

from tools.model_runtime import find_cached_snapshot

MLA_MODEL_CACHE = MLA_REPOSITORY_ROOT / MODEL_CACHE_RELATIVE
MLA_MECHANISM_PATH = MLA_REPOSITORY_ROOT / MECHANISM_RESULT_RELATIVE
MLA_RESULT_DIR = MLA_REPOSITORY_ROOT / MLA_RESULT_DIR_RELATIVE
MLA_EVIDENCE_PATH = MLA_RESULT_DIR / f'71_mla_kv_{RUN_LABEL}.json'
if not MLA_MECHANISM_PATH.is_file():
    raise FileNotFoundError(f'缺少 MLA 机制证据：{MLA_MECHANISM_PATH}')
mechanism_record = json.loads(MLA_MECHANISM_PATH.read_text(encoding='utf-8'))
mechanism_identity = mechanism_record.get('identity', {})
mechanism_ok = (
    mechanism_identity.get('semantic_id') == 'ARCH-MLA-REPRESENTATION-MECHANISM'
    and str(mechanism_record.get('decision', '')).startswith('accept_')
)

def inspect_local_model(model_id, expected_representation):
    snapshot = find_cached_snapshot(model_id, MLA_MODEL_CACHE)
    if snapshot is None:
        return {'model_id': model_id, 'asset_ready': False, 'representation': None,
                'expected_representation': expected_representation, 'reason': 'asset_missing'}
    config = json.loads((snapshot / 'config.json').read_text(encoding='utf-8'))
    if config.get('kv_lora_rank') and config.get('qk_rope_head_dim'):
        representation = 'mla'
    elif config.get('num_key_value_heads'):
        representation = 'gqa' if config.get('num_key_value_heads') < config.get('num_attention_heads', 0) else 'mha'
    else:
        representation = 'unknown'
    weight_bytes = sum(
        path.stat().st_size for path in snapshot.rglob('*')
        if path.is_file() and path.suffix in {'.safetensors', '.bin'}
    )
    weight_gb = weight_bytes / 1024**3
    estimated_runtime_gb = weight_gb * 1.2 + 1.0
    return {
        'model_id': model_id, 'revision': snapshot.name, 'snapshot': str(snapshot),
        'asset_ready': True, 'representation': representation,
        'expected_representation': expected_representation,
        'representation_ok': representation == expected_representation,
        'weight_files_gb': round(weight_gb, 3),
        'estimated_runtime_gb': round(estimated_runtime_gb, 3),
        'capacity_ok': estimated_runtime_gb <= GPU_MEMORY_LIMIT_GB,
    }

MLA_MODEL_ADMISSION = {
    'baseline': inspect_local_model(MLA_BASELINE_MODEL, 'gqa'),
    'candidate': inspect_local_model(MLA_CANDIDATE_MODEL, 'mla'),
}
admission_failures = []
if not mechanism_ok:
    admission_failures.append('mechanism_evidence_not_accepted')
for role, record in MLA_MODEL_ADMISSION.items():
    if not record.get('asset_ready'):
        admission_failures.append(f'{role}.asset_missing')
    elif not record.get('representation_ok'):
        admission_failures.append(f'{role}.representation_mismatch')
    elif not record.get('capacity_ok'):
        admission_failures.append(f'{role}.capacity_exceeded')
MLA_ADMISSION = {
    'status': 'runnable' if not admission_failures else 'blocked',
    'failures': admission_failures,
    'mechanism_ok': mechanism_ok,
    'models': MLA_MODEL_ADMISSION,
}
print(json.dumps(MLA_ADMISSION, ensure_ascii=False, indent=2))

```

#### 5.3 Inspect the frozen workload and the admission result

Both models use the same JSONL, generation length, concurrency, warmup, and repeat count. Differences in tokenizer and architecture still count as observational differences; when admission fails, the explicit reason is kept and a meaningless single-sided baseline is not run.

```python
# Read-only display; return to 5.1 when the request conditions need to be changed.
workload_path = MLA_REPOSITORY_ROOT / MLA_WORKLOAD
if not workload_path.is_file():
    raise FileNotFoundError(f'冻结 workload 不存在：{workload_path}')
workload_rows = [json.loads(line) for line in workload_path.read_text(encoding='utf-8').splitlines() if line.strip()]
if len(workload_rows) != MLA_BACKEND_WORKLOAD['num_prompts']:
    raise ValueError('MLA_BACKEND_WORKLOAD.num_prompts 与 JSONL 请求数不一致')
print({'workload': MLA_WORKLOAD, **MLA_BACKEND_WORKLOAD, 'admission_status': MLA_ADMISSION['status']})

```

#### 5.4 Run the backend benchmark in sequence after admission passes

The execution cell automatically reloads the shared runtime and starts the GQA and MLA services in sequence; each service is fully cleaned up before the next one starts. When the current candidate is missing or the capacity does not fit, the step is skipped automatically, no model is downloaded, no backend is upgraded, and no fake baseline is produced.

```python
MLA_RESULT_DIR.mkdir(parents=True, exist_ok=True)
MLA_RESULT_PATHS = {
    role: MLA_RESULT_DIR / f'71_{role}_{RUN_LABEL}.json'
    for role in ('baseline', 'candidate')
}
MLA_BACKEND_REPORTS = None
MLA_BACKEND_FAILURES = {}
if RUN_BACKEND_IF_ADMITTED and MLA_ADMISSION['status'] == 'runnable':
    import importlib
    from tools import backend_runtime
    from tools import inference_project_runtime as inference_runtime
    backend_runtime = importlib.reload(backend_runtime)
    inference_runtime = importlib.reload(inference_runtime)
    MLA_BACKEND_REPORTS = {}
    for role in ('baseline', 'candidate'):
        model_record = MLA_MODEL_ADMISSION[role]
        server = log_handle = None
        try:
            server, log_handle, port, selected_dtype, _ = inference_runtime.start_optional_vllm(
                model_id=model_record['snapshot'], model_source='local', cache_dir=MLA_MODEL_CACHE,
                dtype=MLA_DTYPE, max_model_len=2048, gpu_memory_utilization=0.8,
                enforce_eager=True, served_model_name=model_record['model_id'],
                log_path=MLA_RESULT_DIR / f'71_{role}_{RUN_LABEL}.log',
            )
            MLA_BACKEND_REPORTS[role] = inference_runtime.run_backend_benchmark(
                project='71', base_url=f'http://127.0.0.1:{port}', model=model_record['model_id'],
                label=f'mla_{role}', output=MLA_RESULT_PATHS[role], workload=MLA_WORKLOAD,
                num_prompts=MLA_BACKEND_WORKLOAD['num_prompts'],
                max_tokens=MLA_BACKEND_WORKLOAD['max_tokens'],
                concurrency=MLA_BACKEND_WORKLOAD['concurrency'], warmup=MLA_BACKEND_WORKLOAD['warmup'],
                repeats=MLA_BACKEND_WORKLOAD['repeats'], temperature=MLA_BACKEND_WORKLOAD['temperature'],
                backend='vllm', dtype=selected_dtype, role=role, include_requests=True,
                measure_device_peak_memory=True, quiet=True,
            )
        except Exception as exc:
            MLA_BACKEND_FAILURES[role] = {'type': type(exc).__name__, 'message': str(exc)}
            break
        finally:
            inference_runtime.stop_optional_vllm(server, log_handle)
    if MLA_BACKEND_FAILURES:
        print(json.dumps({'backend_failures': MLA_BACKEND_FAILURES}, ensure_ascii=False, indent=2))
        MLA_BACKEND_REPORTS = None
else:
    reason = MLA_ADMISSION['failures'] if MLA_ADMISSION['status'] != 'runnable' else ['execution_disabled']
    print({'backend_run': 'skipped', 'reason': reason})

```

#### 5.5 Verify the comparable conditions and runtime evidence

If 5.4 has run, first verify the request count, output cap, concurrency, warmup, and repeat count, then inspect TTFT, TPOT, throughput, and device memory. If admission is blocked, show the state-volume comparison at the longest sequence in the mechanism evidence; missing values stay empty and are not replaced with zero.

```python
if MLA_BACKEND_REPORTS is None and all(path.is_file() for path in MLA_RESULT_PATHS.values()):
    MLA_BACKEND_REPORTS = {role: json.loads(path.read_text(encoding='utf-8'))
                           for role, path in MLA_RESULT_PATHS.items()}
if MLA_BACKEND_REPORTS is not None:
    comparable_keys = ('requests', 'max_tokens', 'concurrency', 'warmup', 'repeats')
    baseline_workload = MLA_BACKEND_REPORTS['baseline']['workload']
    candidate_workload = MLA_BACKEND_REPORTS['candidate']['workload']
    mismatches = [key for key in comparable_keys if baseline_workload.get(key) != candidate_workload.get(key)]
    if mismatches:
        raise ValueError(f'backend workload 不一致：{mismatches}')
    for role, report in MLA_BACKEND_REPORTS.items():
        metrics = report['metrics']
        normalized = report.get('normalized_result', {})
        print(role, {
            'model': report['model'],
            'ttft_ms': metrics['ttft_ms'],
            'tpot_ms': metrics['tpot_ms'],
            'throughput_tokens_per_s': metrics['output_token_throughput_per_s'],
            'peak_memory_mb': normalized.get('metrics', {}).get('peak_memory_mb'),
        })
else:
    mechanism_rows = mechanism_record.get('metrics', {}).get('rows', [])
    longest = max((row.get('sequence_length', 0) for row in mechanism_rows), default=0)
    mechanism_view = [
        {key: row.get(key) for key in ('sequence_length', 'representation', 'cache_bytes',
                                        'materialized_kv_bytes', 'mean_step_ms', 'peak_memory_mb')}
        for row in mechanism_rows if row.get('sequence_length') == longest
    ]
    print(json.dumps({'backend_pair': 'not_recorded', 'mechanism_longest_sequence': mechanism_view},
                     ensure_ascii=False, indent=2))

```

#### 5.6 Save the architecture evidence and form a judgment

Whether or not the backend can run, an `ARCH-MLA-KV` evidence record is saved: when admission is blocked, the mechanism source and the blocking reason are recorded; when the real pair succeeds, the observational cost is recorded. Cross-model comparisons are always marked `observational` and still need a matched quality set and kernel evidence before they can be handed to 61 to form an adoption judgment.

```python
from tools.architecture_result_schema import make_producer_record, save_record

reports_ok = (
    MLA_BACKEND_REPORTS is not None
    and set(MLA_BACKEND_REPORTS) == {'baseline', 'candidate'}
    and all(report.get('metrics', {}).get('successful_requests') == MLA_BACKEND_WORKLOAD['num_prompts']
            and report.get('metrics', {}).get('failed_requests') == 0
            for report in MLA_BACKEND_REPORTS.values())
)

def backend_cost(report):
    metrics = report.get('metrics', {})
    normalized_metrics = report.get('normalized_result', {}).get('metrics', {})
    return {
        'ttft_ms': metrics.get('ttft_ms'), 'tpot_ms': metrics.get('tpot_ms'),
        'throughput_tokens_per_s': metrics.get('output_token_throughput_per_s'),
        'peak_memory_mb': normalized_metrics.get('peak_memory_mb'),
    }

mechanism_rows = mechanism_record.get('metrics', {}).get('rows', [])
longest = max((row.get('sequence_length', 0) for row in mechanism_rows), default=0)
theoretical_cost = {
    row['representation']: {
        'sequence_length': row.get('sequence_length'), 'cache_bytes': row.get('cache_bytes'),
        'materialized_kv_bytes': row.get('materialized_kv_bytes'),
    }
    for row in mechanism_rows
    if row.get('sequence_length') == longest and row.get('representation') in {'gqa_shared_kv', 'latent_kv_absorbed_proxy'}
}
if reports_ok:
    record_status, evidence_level = 'ok', 'observational_gpu_benchmark'
    failure = {}
    decision_reason = '真实配对完成；仍需匹配质量集与 MLA kernel 证据'
    cost = {role: backend_cost(report) for role, report in MLA_BACKEND_REPORTS.items()}
elif MLA_BACKEND_FAILURES:
    record_status, evidence_level = 'failed', 'theoretical'
    failure = {'reason': 'backend_execution_failed', 'details': MLA_BACKEND_FAILURES}
    decision_reason = '后端执行失败，保留机制证据并修复后复测'
    cost = {'theoretical_mechanism': theoretical_cost}
else:
    record_status, evidence_level = 'blocked', 'theoretical'
    failure = {'reason': 'backend_admission_blocked', 'details': MLA_ADMISSION['failures']}
    decision_reason = '机制证据有效，但真实 MLA 候选尚未通过资产与容量准入'
    cost = {'theoretical_mechanism': theoretical_cost}

architecture_record = make_producer_record(
    semantic_id='ARCH-MLA-KV', comparison_mode='observational',
    source={
        'notebook': '02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark.ipynb',
        'mechanism_result': str(MLA_MECHANISM_PATH.relative_to(MLA_REPOSITORY_ROOT)),
        'raw_result_paths': {role: str(path.relative_to(MLA_REPOSITORY_ROOT))
                             for role, path in MLA_RESULT_PATHS.items() if path.is_file()},
    },
    runtime={'backend': 'vllm', 'dtype': MLA_DTYPE, 'device': 'cuda',
             'gpu_memory_limit_gb': GPU_MEMORY_LIMIT_GB, 'run_label': RUN_LABEL},
    workload={'source': MLA_WORKLOAD, **MLA_BACKEND_WORKLOAD},
    baseline={'name': 'gqa_reference', **MLA_MODEL_ADMISSION['baseline']},
    candidates=[{'name': 'mla_candidate', **MLA_MODEL_ADMISSION['candidate']}],
    quality={'status': 'not_recorded', 'reason': 'independent matched quality set is required'},
    cost=cost,
    mechanism={
        'source_identity': mechanism_identity, 'mechanism_accepted': mechanism_ok,
        'baseline_representation': 'gqa', 'candidate_representation': 'mla',
        'backend_capability_observed': reports_ok,
        'theoretical_ledger_is_measured_memory': False,
    },
    evidence_level=evidence_level, status=record_status, failure=failure,
    decision={'status': 'tune', 'reason': decision_reason,
              'next_action': ('add matched quality and kernel evidence' if reports_ok
                              else 'provide a local MLA artifact that fits the memory budget')},
)
if MLA_EVIDENCE_PATH.exists():
    print(f'Evidence already exists and was not overwritten: {MLA_EVIDENCE_PATH.relative_to(MLA_REPOSITORY_ROOT)}')
else:
    save_record(MLA_EVIDENCE_PATH, architecture_record)
    print(f'Saved evidence: {MLA_EVIDENCE_PATH.relative_to(MLA_REPOSITORY_ROOT)}')
print(json.dumps({'status': record_status, 'decision': architecture_record['decision'],
                  'admission': MLA_ADMISSION['status']}, ensure_ascii=False, indent=2))

```

## Related Reading

- [61. Model Architecture Exploration](./61_Model_Architecture_Exploration.md)
- [74. Profiling-Driven End-to-End Optimization](./74_Profiling_Driven_End_to_End_Optimization.md)
- [81. Distributed Inference Project](./81_Distributed_Inference_Project.md)