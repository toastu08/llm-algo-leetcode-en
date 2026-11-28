# 75. Optimizer Execution Path Benchmark | Optimizer Execution Path Benchmark

**Difficulty:** Hard | **Environment:** CPU to verify the comparison rules; a single GPU to measure the execution paths | **Tags:** `AdamW`, `foreach`, `fused`, `benchmark comparison` | **Audience:** readers who need to understand what makes up the training-step time

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/75_Optimizer_Execution_Path_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The same AdamW update can run tensor by tensor, or through the foreach or fused path. Measuring the optimizer call on its own shows the difference between the paths themselves, but a training step also includes the forward and backward passes; this section uses a fixed small training task to check whether a local speedup carries through to the whole, and checks the memory and parameter results at the same time. The learning rate stays fixed, and no scheduler sweep is performed.

**Keywords:** `AdamW`, `optimizer execution path`, `training step`, `CUDA events`

## Prerequisite Reading

First look at how the optimizer updates parameters, then use the measurement conventions of the training baseline to explain the time and memory of the complete training step.
- [12. Optimizer Updates and Learning Rate Scheduling](./12_Optimizer_Updates_and_Learning_Rate_Scheduling.md)
- [73. Training Performance Analysis](./73_Training_Performance_Analysis.md)

### Step 1: Fix the training conditions and compare the AdamW execution paths

All three candidates still use AdamW: single-tensor processes tensors one by one, foreach submits operations on tensors of the same kind in a batch, and fused fuses several operations within the update. Only the execution path is switched in the comparison, while the learning rate, weight decay, initial parameters, gradients, and random seed are kept identical; the realized gain also depends on tensor layout and device, so the optimizer call and the complete training step are both measured.

| Comparison Item | Fixed Conditions | Recorded Evidence |
|:---|:---|:---|
| Optimizer call | Same total element count; many small tensors and few large tensors used separately | AdamW single-step time, peak allocated memory |
| Complete training step | Same MLP, inputs, targets, batch, and update count | Median training-step time, peak memory, final loss |
| Numerical check | Same initial parameters, gradients, learning rate, and weight decay | Maximum parameter error relative to the single-tensor path |
| Adoption gate | Complete training step at least 5% faster, memory increase no more than 256 MiB, and maximum parameter error no more than 1e-4 | `accept` or `tune` plus the result of each gate |

![AdamW execution path comparison flow](../public/02_PyTorch_Algorithms/75_optimizer_execution_paths.svg)

### Step 2: How tensor layout changes update cost

The two layouts have the same total element count; what changes is the number of tensors and the size of each tensor. The tensor-by-tensor path may repeatedly pay scheduling and kernel launch overhead; foreach and fused have the opportunity to combine this work, but the actual difference also depends on shape, data type, and the PyTorch/CUDA version. This comparison is used to explain the cost introduced by tensor organization and does not serve as an adoption basis on its own.

| Layout | Number of Tensors | Elements per Tensor | Total Elements |
|:---|---:|---:|---:|
| Many small tensors | 256 | 65,536 | 16,777,216 |
| Few large tensors | 4 | 4,194,304 | 16,777,216 |

### Step 3: Decide adoption with the complete training step and numerical error

The optimizer update accounts for only part of the complete training step, so a local speedup is diluted by the time of the forward and backward passes. Let the optimizer-update share of the baseline be $p$, the local speedup of the update path be $s$, and the time of the remaining stages stay unchanged; then the complete training-step speedup is

$$S = \frac{1}{(1-p)+p/s}$$

where $S$ is the complete training-step speedup. For example, with $p=0.2$ and $s=2$, $S\approx1.11$, not 2. The formula is used to show the upper bound of the local gain; the final basis is still the measured complete training step of the pair, together with the memory increase and parameter error.

| Evidence | Comparison Method | Use |
|:---|:---|:---|
| Median optimizer single step | Each of the two tensor layouts compared against the single-tensor path | Explain local update overhead; not an adoption gate |
| Median complete training step | Fixed MLP, inputs, and measurement rounds; candidate paired with the baseline | Primary speed gate |
| Peak allocated memory | Peak measured over the complete training step | Limit the extra resource cost |
| Maximum absolute parameter error | Updated parameters compared item by item | Check differences in the numerical path |

![Local optimizer speedup limited by the training-step share](../public/02_PyTorch_Algorithms/75_optimizer_speedup_limit.svg)

### Step 4: Check the candidate contract and screen the execution paths

Candidate iteration, field reading, and result aggregation are already provided. Complete the three checks: the shared training conditions, the execution-path mapping, and the adoption gates; the tests cover configuration drift, a missing candidate, a locally faster timing with insufficient full-step gain, and failures of the memory or numerical gate.

| Task and Purpose | Known Conditions | Completion Criteria | Test Verification |
|:---|:---|:---|:---|
| TODO 1: Check the shared training conditions | AdamW, learning rate, weight decay, and scheduler | All candidates use the same configuration | Configuration drift or a mismatched optimizer is judged invalid |
| TODO 2: Check the execution path | foreach/fused switches and candidate names | The switches match the path definition | A path mismatch is judged invalid |
| TODO 3: Screen the adoptable paths | Complete training step, memory, and parameter error in the paired records | All three gates pass at once; optimizer-only timing does not participate in admission | Insufficient full-step gain, exceeded memory, or exceeded error all prevent adoption |
| Fixed skeleton behavior | Candidate set, workload/seed identity, and measurement fields | Incomplete or incomparable evidence returns pending | A missing measurement and a wrong threshold both return pending |


```python
import math
from typing import Dict, List

```


```python
OPTIMIZER_PATHS = {
    'single_tensor': {'foreach': False, 'fused': False},
    'foreach': {'foreach': True, 'fused': False},
    'fused': {'foreach': None, 'fused': True},
}

def validate_comparison_contract(
    candidates: List[Dict[str, object]],
    learning_rate: float,
    weight_decay: float,
) -> Dict[str, object]:
    """Confirm that the candidates change only the AdamW execution path."""
    names = [row.get('name') for row in candidates]
    errors = []
    if len(names) != len(set(names)):
        errors.append('duplicate_candidate')
    if set(names) != set(OPTIMIZER_PATHS):
        errors.append('candidate_set_mismatch')
    for row in candidates:
        name = row.get('name')
        if name not in OPTIMIZER_PATHS:
            continue
        # ==========================================
        # TODO 1: Check the shared training configuration
        # common_config_matches = ???  # bool; AdamW, learning rate, weight decay, and scheduler match the baseline
        # ==========================================
        raise NotImplementedError('TODO 1：请核对共同配置')
        if not common_config_matches:
            errors.append(f'{name}:common_config_mismatch')
        # ==========================================
        # TODO 2: Check the candidate execution path
        # execution_path_matches = ???  # bool; the foreach/fused switches match the path definition of this candidate
        # ==========================================
        raise NotImplementedError('TODO 2：请核对执行路径')
        if not execution_path_matches:
            errors.append(f'{name}:execution_path_mismatch')
    return {'valid': not errors, 'errors': errors}

def select_optimizer_path(
    records: List[Dict[str, object]],
    minimum_speedup: float = 1.05,
    max_memory_increase_mb: float = 256.0,
    max_parameter_error: float = 1e-4,
) -> Dict[str, object]:
    """Screen paths only by the complete training-step gain, the memory gate, and the numerical gate."""
    names = [row.get('name') for row in records]
    thresholds = (minimum_speedup, max_memory_increase_mb, max_parameter_error)
    invalid_threshold = any(
        not isinstance(value, (int, float)) or not math.isfinite(value)
        for value in thresholds
    )
    if (
        invalid_threshold
        or minimum_speedup <= 0
        or max_memory_increase_mb < 0
        or max_parameter_error < 0
    ):
        return {
            'decision': 'pending',
            'reason': 'invalid_threshold',
            'selected': None,
        }
    if len(names) != len(set(names)) or set(names) != set(OPTIMIZER_PATHS):
        return {
            'decision': 'pending',
            'reason': 'candidate_set_mismatch',
            'selected': None,
        }
    baseline = next(row for row in records if row.get('name') == 'single_tensor')
    if baseline.get('status') != 'ok':
        return {
            'decision': 'pending',
            'reason': 'baseline_unusable',
            'selected': None,
        }
    for row in records:
        if (
            row.get('status') != 'ok'
            or row.get('workload_id') != baseline.get('workload_id')
            or row.get('seed') != baseline.get('seed')
        ):
            return {
                'decision': 'pending',
                'reason': 'incomparable_evidence',
                'selected': None,
            }
        values = [
            row.get(key)
            for key in (
                'training_step_ms',
                'peak_allocated_mb',
                'max_parameter_error',
            )
        ]
        invalid_measurement = any(
            not isinstance(value, (int, float)) or not math.isfinite(value)
            for value in values
        )
        if (
            invalid_measurement
            or row['training_step_ms'] <= 0
            or row['peak_allocated_mb'] < 0
            or row['max_parameter_error'] < 0
        ):
            return {
                'decision': 'pending',
                'reason': 'missing_measurement',
                'selected': None,
            }
    evaluated = []
    for row in records:
        if row is baseline:
            continue
        speedup = baseline['training_step_ms'] / row['training_step_ms']
        memory_increase = row['peak_allocated_mb'] - baseline['peak_allocated_mb']
        parameter_error = row['max_parameter_error']
        # ==========================================
        # TODO 3: Screen the adoptable paths
        # eligible = ???  # bool; the complete training-step speedup, memory increase, and parameter error all pass the gates
        # ==========================================
        raise NotImplementedError('TODO 3：请筛选可采用路径')
        evaluated.append({
            'name': row['name'],
            'eligible': eligible,
            'training_speedup': speedup,
            'optimizer_step_ms': row.get('optimizer_step_ms'),
        })
    selected = [row for row in evaluated if row['eligible']]
    selected.sort(key=lambda row: -row['training_speedup'])
    return {
        'decision': 'accept' if selected else 'tune',
        'selected': selected[0]['name'] if selected else None,
        'candidates': evaluated,
    }

```


```python
def test_contract_rejects_incomplete_and_duplicate_candidates():
    """Candidates must be complete and free of duplicates."""
    candidates = [
        {
            'name': name,
            'optimizer': 'AdamW',
            'learning_rate': 1e-4,
            'weight_decay': 0.01,
            'scheduler': None,
            **path,
        }
        for name, path in OPTIMIZER_PATHS.items()
    ]
    assert validate_comparison_contract(candidates, 1e-4, 0.01)['valid']
    assert not validate_comparison_contract(candidates[:-1], 1e-4, 0.01)['valid']
    duplicated = candidates + [dict(candidates[0])]
    assert not validate_comparison_contract(duplicated, 1e-4, 0.01)['valid']

def test_contract_rejects_common_config_drift():
    """Reject candidates whose optimizer or shared training conditions change."""
    candidates = [
        {
            'name': name,
            'optimizer': 'AdamW',
            'learning_rate': 1e-4,
            'weight_decay': 0.01,
            'scheduler': None,
            **path,
        }
        for name, path in OPTIMIZER_PATHS.items()
    ]
    drifted = [dict(row) for row in candidates]
    drifted[1]['learning_rate'] = 2e-4
    assert not validate_comparison_contract(drifted, 1e-4, 0.01)['valid']
    wrong_optimizer = [dict(row) for row in candidates]
    wrong_optimizer[0]['optimizer'] = 'SGD'
    assert not validate_comparison_contract(wrong_optimizer, 1e-4, 0.01)['valid']

def test_contract_rejects_execution_path_mismatch():
    """The candidate switches must match their foreach/fused path definition."""
    candidates = [
        {
            'name': name,
            'optimizer': 'AdamW',
            'learning_rate': 1e-4,
            'weight_decay': 0.01,
            'scheduler': None,
            **path,
        }
        for name, path in OPTIMIZER_PATHS.items()
    ]
    wrong_path = [dict(row) for row in candidates]
    wrong_path[1]['fused'] = True
    assert not validate_comparison_contract(wrong_path, 1e-4, 0.01)['valid']

def _selection_fixture():
    """Build a comparable baseline and two AdamW execution-path records."""
    baseline = {
        'name': 'single_tensor', 'status': 'ok', 'workload_id': 'mlp-v1',
        'seed': 42, 'training_step_ms': 10.0, 'optimizer_step_ms': 2.0,
        'peak_allocated_mb': 900.0, 'max_parameter_error': 0.0,
    }
    foreach = {
        'name': 'foreach', 'status': 'ok', 'workload_id': 'mlp-v1',
        'seed': 42, 'training_step_ms': 9.0, 'optimizer_step_ms': 1.0,
        'peak_allocated_mb': 910.0, 'max_parameter_error': 1e-6,
    }
    fused = {
        'name': 'fused', 'status': 'ok', 'workload_id': 'mlp-v1',
        'seed': 42, 'training_step_ms': 9.8, 'optimizer_step_ms': 0.5,
        'peak_allocated_mb': 910.0, 'max_parameter_error': 1e-6,
    }
    return baseline, foreach, fused

def test_selection_requires_complete_comparable_candidates():
    """With a missing candidate or a different seed, the selection must stay pending."""
    baseline, foreach, fused = _selection_fixture()
    assert select_optimizer_path([baseline, fused])['decision'] == 'pending'
    mismatched = {**foreach, 'seed': 7}
    assert select_optimizer_path([baseline, mismatched, fused])['decision'] == 'pending'

def test_selection_uses_full_step_not_local_optimizer_time():
    """Do not adopt when the local optimizer is faster but the complete training step misses the gate."""
    baseline, foreach, fused = _selection_fixture()
    no_gain = {**foreach, 'training_step_ms': 10.0}
    local_only = {**fused, 'training_step_ms': 9.8}
    result = select_optimizer_path([baseline, no_gain, local_only])
    assert result['decision'] == 'tune'
    assert all(not item['eligible'] for item in result['candidates'])

def test_selection_accepts_fastest_candidate_passing_all_gates():
    """Select the qualified candidate once the complete training-step, memory, and numerical gates pass."""
    baseline, foreach, fused = _selection_fixture()
    result = select_optimizer_path([baseline, foreach, fused])
    assert result['decision'] == 'accept'
    assert result['selected'] == 'foreach'

def test_selection_rejects_memory_and_numeric_gate_failures():
    """A faster candidate must still pass the memory-increase and parameter-error gates."""
    baseline, foreach, fused = _selection_fixture()
    no_gain = {**foreach, 'training_step_ms': 10.0}
    memory_blocked = {**fused, 'training_step_ms': 9.0, 'peak_allocated_mb': 1200.0}
    error_blocked = {**fused, 'training_step_ms': 9.0, 'max_parameter_error': 1e-2}
    assert select_optimizer_path([baseline, no_gain, memory_blocked])['decision'] == 'tune'
    assert select_optimizer_path([baseline, no_gain, error_blocked])['decision'] == 'tune'

def test_selection_marks_invalid_evidence_pending():
    """Return pending when evidence is missing or non-finite, or when a threshold is invalid."""
    baseline = {
        'name': 'single_tensor', 'status': 'ok', 'workload_id': 'mlp-v1',
        'seed': 42, 'training_step_ms': 10.0, 'optimizer_step_ms': 2.0,
        'peak_allocated_mb': 900.0, 'max_parameter_error': 0.0,
    }
    foreach = {
        'name': 'foreach', 'status': 'ok', 'workload_id': 'mlp-v1',
        'seed': 42, 'training_step_ms': 9.0, 'optimizer_step_ms': 1.0,
        'peak_allocated_mb': 910.0, 'max_parameter_error': 1e-6,
    }
    fused = {**foreach, 'name': 'fused'}
    missing = {**fused}
    del missing['peak_allocated_mb']
    assert select_optimizer_path([baseline, foreach, missing])['decision'] == 'pending'
    non_finite = {**fused, 'training_step_ms': float('nan')}
    assert select_optimizer_path([baseline, foreach, non_finite])['decision'] == 'pending'
    assert select_optimizer_path([baseline, foreach, fused], minimum_speedup=0)['decision'] == 'pending'

test_contract_rejects_incomplete_and_duplicate_candidates()
test_contract_rejects_common_config_drift()
test_contract_rejects_execution_path_mismatch()
test_selection_requires_complete_comparable_candidates()
test_selection_uses_full_step_not_local_optimizer_time()
test_selection_accepts_fastest_candidate_passing_all_gates()
test_selection_rejects_memory_and_numeric_gate_failures()
test_selection_marks_invalid_evidence_pending()
print('AdamW 执行路径契约、证据有效性与采用门槛测试通过。')

```

🛑 **STOP HERE** 🛑

## Reference Code and Analysis

### Code


```python
OPTIMIZER_PATHS = {
    'single_tensor': {'foreach': False, 'fused': False},
    'foreach': {'foreach': True, 'fused': False},
    'fused': {'foreach': None, 'fused': True},
}

def validate_comparison_contract(
    candidates: List[Dict[str, object]],
    learning_rate: float,
    weight_decay: float,
) -> Dict[str, object]:
    """Verify that the candidates change only the AdamW execution path."""
    names = [row.get('name') for row in candidates]
    errors = []
    if len(names) != len(set(names)):
        errors.append('duplicate_candidate')
    if set(names) != set(OPTIMIZER_PATHS):
        errors.append('candidate_set_mismatch')
    for row in candidates:
        name = row.get('name')
        if name not in OPTIMIZER_PATHS:
            continue
        # TODO 1: Check the shared training configuration
        common_config_matches = (
            row.get('optimizer') == 'AdamW'
            and row.get('learning_rate') == learning_rate
            and row.get('weight_decay') == weight_decay
            and row.get('scheduler') is None
        )
        # TODO 2: Check the candidate execution path
        execution_path_matches = {
            'foreach': row.get('foreach'),
            'fused': row.get('fused'),
        } == OPTIMIZER_PATHS[name]
        if not common_config_matches:
            errors.append(f'{name}:common_config_mismatch')
        if not execution_path_matches:
            errors.append(f'{name}:execution_path_mismatch')
    return {'valid': not errors, 'errors': errors}

def select_optimizer_path(
    records: List[Dict[str, object]],
    minimum_speedup: float = 1.05,
    max_memory_increase_mb: float = 256.0,
    max_parameter_error: float = 1e-4,
) -> Dict[str, object]:
    """Screen execution paths by the complete training step, memory, and numerical gates."""
    import math

    thresholds = (minimum_speedup, max_memory_increase_mb, max_parameter_error)
    invalid_threshold = any(
        not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in thresholds
    )
    if invalid_threshold or minimum_speedup <= 0:
        return {
            'decision': 'pending',
            'reason': 'invalid_threshold',
            'selected': None,
        }
    names = [row.get('name') for row in records]
    if len(names) != len(set(names)) or set(names) != set(OPTIMIZER_PATHS):
        return {
            'decision': 'pending',
            'reason': 'candidate_set_mismatch',
            'selected': None,
        }
    baseline = next(row for row in records if row.get('name') == 'single_tensor')
    required = ('training_step_ms', 'peak_allocated_mb', 'max_parameter_error')
    for row in records:
        if (
            row.get('status') != 'ok'
            or row.get('workload_id') != baseline.get('workload_id')
            or row.get('seed') != baseline.get('seed')
        ):
            return {
                'decision': 'pending',
                'reason': 'incomparable_evidence',
                'selected': None,
            }
        values = [row.get(key) for key in required]
        invalid_measurement = any(
            not isinstance(value, (int, float)) or not math.isfinite(value)
            for value in values
        )
        if (
            invalid_measurement
            or row['training_step_ms'] <= 0
            or row['peak_allocated_mb'] < 0
            or row['max_parameter_error'] < 0
        ):
            return {
                'decision': 'pending',
                'reason': 'invalid_measurement',
                'selected': None,
            }
    evaluated = []
    for row in records:
        if row is baseline:
            continue
        speedup = baseline['training_step_ms'] / row['training_step_ms']
        memory_increase = row['peak_allocated_mb'] - baseline['peak_allocated_mb']
        error = row['max_parameter_error']
        # TODO 3: Screen the adoptable paths
        eligible = (
            speedup >= minimum_speedup
            and memory_increase <= max_memory_increase_mb
            and error <= max_parameter_error
        )
        evaluated.append({
            'name': row['name'],
            'eligible': eligible,
            'training_speedup': round(speedup, 4),
            'optimizer_step_ms': row.get('optimizer_step_ms'),
            'peak_memory_increase_mb': round(memory_increase, 3),
            'max_parameter_error': error,
        })
    selected = [row for row in evaluated if row['eligible']]
    selected.sort(key=lambda row: (-row['training_speedup'], row['peak_memory_increase_mb']))
    return {
        'decision': 'accept' if selected else 'tune',
        'selected': selected[0]['name'] if selected else None,
        'candidates': evaluated,
    }

```

### Analysis

First fix the shared training conditions, then check the execution paths, and finally decide on adoption based on the complete training-step results.

**TODO 1:** `common_config_matches` checks whether the optimizer, learning rate, weight decay, and scheduler are consistent. If these conditions change, the measured difference cannot be attributed to the execution path; the corresponding tests cover a missing candidate, a mismatched optimizer, and configuration drift.

**TODO 2:** `execution_path_matches` checks the foreach/fused switches against the candidate name item by item; a mismatch rejects the comparison, and the corresponding test changes one switch to verify the failure path.

**TODO 3:** `eligible` requires the complete training-step speedup, the memory increase, and the parameter error to all meet their thresholds at the same time. The optimizer-only time explains the local change only and cannot replace the full-step gain; the tests cover no gain, exceeded memory, exceeded error, and `pending` when the evidence is insufficient.

### Step 5 (Project Experiment): Measure the AdamW execution paths

The CPU part verifies the candidate contract and the adoption rules; the single-GPU part measures the three AdamW execution paths in PyTorch. The experiment uses the fixed tensors and the small MLP in the repository, does not download models or datasets, and outputs the raw measurement JSON and the adoption-decision JSON.

| Checked Content | CPU Exercise and Tests | Single-GPU Experiment and Results |
|:---|:---|:---|
| Comparison contract | Check whether the candidates, learning rate, weight decay, and scheduler are consistent | Fix the AdamW configuration and the same set of initial weights, and switch only the execution path |
| Performance evidence | Use sample records to test the decision logic | Measure the optimizer call and the complete training step with CUDA events, and record peak memory |
| Adoption judgment | Re-check the three gates: complete training step, memory, and parameter error | Save all repeated samples, the aggregate statistics, and `accept / tune` |

#### 5.1 Run configuration

Runtime environment: `PERF-CUDA-MECHANISM`, with at least 8 GiB of memory on a single card; for environment creation and verification, see the [performance analysis Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart).

The configuration cell only fills in the label and run stage of this run; the fixed training conditions and the adoption gates are provided by the repository benchmark definition. First run 5.1–5.6 in order with `prepare`; after the preflight passes, switch to `measure` and run them in order again, and finally switch to `close` to read the evidence and register the decision.

| Stage | GPU Behavior | Written |
|:---|:---|:---|
| `prepare` | Only checks the environment and the comparison contract | Nothing |
| `measure` | Performs the fixed repeated measurements | Raw measurement JSON |
| `close` | Reuses the saved measurements and does not run the GPU again | Decision registration JSON |


```python
RUN_LABEL = 'replace_with_unique_label'  # Unique label for this experiment.
RUN_STAGE = 'prepare'  # Options: prepare / measure / close; measure uses the GPU, close only reads results.


```

#### 5.2 Environment and result-path preflight

Check CUDA, available memory, write permission on the results directory, and the output paths for the current label; the benchmark is not executed here.

```python
import importlib
import json
import os
from pathlib import Path
import torch

from tools.project_runtime import bootstrap_project_root, save_json_record_once
PROJECT_ROOT = bootstrap_project_root()
benchmark = importlib.import_module('tools.optimizer_path_benchmark')
benchmark = importlib.reload(benchmark)
CONFIG = benchmark.EXPERIMENT_CONFIG
if RUN_STAGE not in {'prepare', 'measure', 'close'}:
    raise ValueError('RUN_STAGE 只能是 prepare、measure 或 close。')
if RUN_STAGE in {'measure', 'close'} and RUN_LABEL == 'replace_with_unique_label':
    raise ValueError('真实运行前请在 5.1 设置唯一 RUN_LABEL。')
RESULTS_DIR = PROJECT_ROOT / 'benchmarks/results/75_optimizer_path'
RAW_PATH = RESULTS_DIR / f'optimizer_path_{RUN_LABEL}.json'
DECISION_PATH = RESULTS_DIR / f'optimizer_path_decision_{RUN_LABEL}.json'
free_bytes, total_bytes = torch.cuda.mem_get_info() if torch.cuda.is_available() else (0, 0)
PREFLIGHT = {'stage': RUN_STAGE, 'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(), 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'free_memory_mb': round(free_bytes / 1024**2, 1), 'result_directory_writable': os.access(PROJECT_ROOT / 'benchmarks/results', os.W_OK), 'raw_path': str(RAW_PATH), 'decision_path': str(DECISION_PATH)}
if RUN_STAGE == 'measure' and (not torch.cuda.is_available() or free_bytes < 2 * 1024**3):
    raise RuntimeError('测量要求 CUDA 可用且当前空闲显存至少 2 GiB。')
if RUN_STAGE == 'measure' and RAW_PATH.exists():
    raise FileExistsError(f'原始证据已存在，不覆盖：{RAW_PATH}；请使用新 RUN_LABEL。')
if RUN_STAGE == 'measure' and not PREFLIGHT['result_directory_writable']:
    raise PermissionError(f'结果目录不可写：{PROJECT_ROOT / "benchmarks/results"}')
print(json.dumps(PREFLIGHT, ensure_ascii=False, indent=2))

```

#### 5.3 Derive candidates and check comparability

Derive the candidates from the fixed experiment configuration loaded in 5.2, and check that the candidates change only the AdamW execution path.

```python
CANDIDATES = [{'name': name, 'optimizer': 'AdamW', 'learning_rate': CONFIG['learning_rate'], 'weight_decay': CONFIG['weight_decay'], 'scheduler': None, 'path': path} for name, path in benchmark.OPTIMIZER_PATHS.items()]
CONTRACT = benchmark.validate_optimizer_candidates(CANDIDATES, learning_rate=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'])
if not CONTRACT['valid']:
    raise RuntimeError(f'比较合同无效：{CONTRACT["errors"]}')
print({'candidate_names': [row['name'] for row in CANDIDATES], 'workloads': benchmark.WORKLOADS, **CONFIG, 'scheduler': None})

```

#### 5.4 Measure and save raw evidence

`measure` performs warmup and repeated measurements and writes the per-run samples and the aggregate values to the raw JSON; other stages skip the GPU measurement.

```python
if RUN_STAGE == 'measure':
    raw_result = benchmark.run_optimizer_path_benchmark(learning_rate=CONFIG['learning_rate'], weight_decay=CONFIG['weight_decay'], seed=CONFIG['seed'], warmup=CONFIG['warmup'], iterations=CONFIG['iterations'], repeats=CONFIG['repeats'])
    raw_result.update({'run_label': RUN_LABEL, 'project': '75', 'semantic_id': 'PERF-OPTIMIZER-PATH', 'thresholds': {key: CONFIG[key] for key in ('minimum_training_speedup', 'maximum_peak_memory_increase_mb', 'maximum_parameter_error')}})
    save_json_record_once(RAW_PATH, raw_result)
    print(f'原始测量已保存：{RAW_PATH}')
else:
    print(f'跳过 GPU 测量：RUN_STAGE={RUN_STAGE}')

```

#### 5.5 Read the measurements and check the evidence

Read the raw record with the same label and check the identity, candidates, layouts, repeat count, and required metrics; stop when the structure or state is incomplete, without re-measuring or rewriting the results.

```python
import math
EVIDENCE = None
DECISION_INPUTS = None
if RUN_STAGE in {'measure', 'close'}:
    if not RAW_PATH.is_file():
        raise FileNotFoundError(f'找不到本标签原始测量：{RAW_PATH}；先运行 RUN_STAGE=measure。')
    EVIDENCE = json.loads(RAW_PATH.read_text(encoding='utf-8'))
    required_top = {'schema_version', 'run_label', 'device', 'torch', 'torch_cuda', 'optimizer', 'learning_rate', 'weight_decay', 'scheduler', 'seed', 'warmup', 'iterations', 'repeats', 'paths', 'training_step'}
    if not required_top.issubset(EVIDENCE) or EVIDENCE['schema_version'] != 'optimizer-path-benchmark/v1' or EVIDENCE['run_label'] != RUN_LABEL:
        raise RuntimeError('原始测量字段、schema 或 RUN_LABEL 不匹配。')
    if EVIDENCE.get('optimizer') != 'AdamW' or EVIDENCE.get('learning_rate') != CONFIG['learning_rate'] or EVIDENCE.get('weight_decay') != CONFIG['weight_decay'] or EVIDENCE.get('scheduler') is not None or any(EVIDENCE.get(key) != CONFIG[key] for key in ('seed', 'warmup', 'iterations', 'repeats')):
        raise RuntimeError('优化器或固定训练条件与实验配置不匹配。')
    expected_names = set(benchmark.OPTIMIZER_PATHS)
    if EVIDENCE['repeats'] != CONFIG['repeats'] or set(EVIDENCE['training_step']) != expected_names or set(EVIDENCE['paths']) != set(benchmark.WORKLOADS):
        raise RuntimeError('候选集合、布局或重复次数与固定合同不匹配。')
    for name, row in EVIDENCE['training_step'].items():
        if row.get('status') != 'ok' or not isinstance(row.get('runs'), list) or len(row['runs']) != CONFIG['repeats']:
            raise RuntimeError(f'{name} 的训练步状态或重复样本数不完整。')
        required_metrics = ('training_step_ms_median', 'peak_allocated_mb_median', 'max_parameter_error_vs_single_tensor')
        values = [row.get(key) for key in required_metrics]
        if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in values) or row['training_step_ms_median'] <= 0 or row['peak_allocated_mb_median'] < 0 or row['max_parameter_error_vs_single_tensor'] < 0:
            raise RuntimeError(f'{name} 缺少必要训练步指标。')
    for layout, paths in EVIDENCE['paths'].items():
        if set(paths) != expected_names:
            raise RuntimeError(f'{layout} 的候选集合不完整。')
        for name, row in paths.items():
            if row.get('status') != 'ok' or not isinstance(row.get('runs'), list) or len(row['runs']) != CONFIG['repeats']:
                raise RuntimeError(f'{layout}/{name} 的状态或重复样本数不完整。')
            path_metrics = (row.get('optimizer_step_ms_median'), row.get('peak_allocated_mb_median'))
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in path_metrics):
                raise RuntimeError(f'{layout}/{name} 缺少必要优化器指标。')
    optimizer_ms = {name: sum(EVIDENCE['paths'][layout][name]['optimizer_step_ms_median'] for layout in EVIDENCE['paths']) / len(EVIDENCE['paths']) for name in benchmark.OPTIMIZER_PATHS}
    DECISION_INPUTS = [{'name': name, 'status': row['status'], 'workload_id': 'fixed_mlp_training_step_v1', 'seed': EVIDENCE['seed'], 'training_step_ms': row['training_step_ms_median'], 'optimizer_step_ms': optimizer_ms[name], 'peak_allocated_mb': row['peak_allocated_mb_median'], 'max_parameter_error': row['max_parameter_error_vs_single_tensor']} for name, row in EVIDENCE['training_step'].items()]
    print(json.dumps({'device': EVIDENCE['device'], 'torch': EVIDENCE['torch'], 'optimizer_only_ms': EVIDENCE['paths'], 'training_step': EVIDENCE['training_step']}, ensure_ascii=False, indent=2))
else:
    print('尚无当前标签实测结果；prepare 阶段不生成测量数据。')

```

#### 5.6 Form the decision and register the result

The complete training-step speedup, the memory increase, and the parameter error jointly decide adoption; `close` reuses the raw evidence from 5.4 and does not run the GPU again.

| Decision | Evidence Condition | Next Step |
|:---|:---|:---|
| `accept` | The evidence is complete and comparable, and at least one candidate passes the complete training-step speedup, memory-increase, and parameter-error gates at the same time | Adopt the qualified path with the highest speedup; the conclusion applies only to this workload |
| `tune` | The evidence is complete and comparable, but no candidate passes all three gates at the same time | Keep the baseline, adjust the execution path or the load, and re-measure |
| `pending` | The label, candidates, repeated samples, or measured values are missing, invalid, or not comparable | Fix the evidence before making a decision |

```python
if RUN_STAGE == 'close':
    decision = benchmark.decide_optimizer_path(DECISION_INPUTS, minimum_training_speedup=CONFIG['minimum_training_speedup'], maximum_peak_memory_increase_mb=CONFIG['maximum_peak_memory_increase_mb'], maximum_parameter_error=CONFIG['maximum_parameter_error'])
    registration = {'schema_version': 'optimizer-path-decision/v1', 'project': '75', 'semantic_id': 'PERF-OPTIMIZER-PATH', 'run_label': RUN_LABEL, 'raw_evidence_path': str(RAW_PATH.relative_to(PROJECT_ROOT)), 'raw_schema': EVIDENCE['schema_version'], 'device': EVIDENCE['device'], 'torch': EVIDENCE['torch'], 'torch_cuda': EVIDENCE['torch_cuda'], 'decision': decision, 'evidence_scope': 'single_gpu_synthetic_mlp_adamw_path_benchmark', 'next_action': '只将结论用于本次 PyTorch、GPU 与 workload；若需迁移到完整模型，另做目标训练验证。'}
    if DECISION_PATH.exists():
        existing = json.loads(DECISION_PATH.read_text(encoding='utf-8'))
        if existing != registration:
            raise FileExistsError(f'同名决策登记内容冲突，不覆盖：{DECISION_PATH}')
        receipt_status = 'already_complete'
    else:
        save_json_record_once(DECISION_PATH, registration)
        receipt_status = 'saved'
    saved_registration = json.loads(DECISION_PATH.read_text(encoding='utf-8'))
    if saved_registration != registration or not RAW_PATH.is_file():
        raise RuntimeError('决策登记与当前原始证据不一致，或原始证据路径不存在。')
    registration_receipt = {'status': receipt_status, 'path': str(DECISION_PATH), 'schema_version': saved_registration['schema_version'], 'run_label': saved_registration['run_label'], 'raw_evidence_path': saved_registration['raw_evidence_path'], 'decision': saved_registration['decision']['decision']}
    print(json.dumps(registration_receipt, ensure_ascii=False, indent=2))
    print(json.dumps(decision, ensure_ascii=False, indent=2))
else:
    print(f'跳过决策登记：RUN_STAGE={RUN_STAGE}；只有 close 写入决策 JSON。')

```

**Current registration result**

| Project Identity | Run Conditions | Raw Evidence | Formal Evidence | Manifest and Handoff | Conclusion |
|:---|:---|:---|:---|:---|:---|
| 75 · `PERF-OPTIMIZER-PATH` · `rtx5070ti_adamw_path_v1` | RTX 5070 Ti Laptop GPU; PyTorch 2.11.0+cu128; fixed MLP; 3 repeats | [Raw measurement JSON](../../benchmarks/results/75_optimizer_path/optimizer_path_rtx5070ti_adamw_path_v1.json) | [Decision JSON](../../benchmarks/results/75_optimizer_path/optimizer_path_decision_rtx5070ti_adamw_path_v1.json) | None; this benchmark does not generate a manifest or handoff | `accept`: `fused` is selected for this workload; the complete training step is 1.691× faster, peak allocated memory decreases by 7.938 MiB, and the maximum parameter error is 1.79e-7; not extrapolated to other models |

## Related Reading

To compare optimizer execution paths with training-memory strategies such as activation recomputation and offload, continue with [76. Activation Checkpoint Offload Benchmark](./76_Activation_Checkpoint_Offload_Benchmark.md).