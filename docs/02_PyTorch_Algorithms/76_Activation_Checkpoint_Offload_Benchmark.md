# 76. Activation Checkpoint Offload Benchmark | Activation / Checkpoint / Offload 对比项目

**Difficulty:** Hard | **Environment:** CPU can complete the correctness verification; GPU is used for the strategy benchmark | **Tags:** `memory optimization`, `Checkpoint/Offload`, `benchmark comparison` | **Audience:** learners preparing to compare training memory strategies

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The earlier content described how activations participate in the backward pass and the trade-offs among saving, recomputation, and transfer. Around the same training task, this section compares checkpoint, offload, and hybrid schemes and observes how they change memory usage, training speed, and run stability. After completing it, you should be able to judge from memory pressure and speed cost which strategy is worth further verification.

**Keywords:** `activation`, `checkpoint`, `offload`, `memory`, `benchmark`

---

## Prerequisite Reading

**Introduction:** First understand how checkpoint and offload change how activations are saved and computed, then refer to the measurement convention in section 73 to compare the memory gains and speed costs of different strategies under the same training task.
- [19. Activation Checkpointing](./19_Activation_Checkpointing.md)
- [42. Activation Offload](./42_Activation_Offload.md)
- [73. Training Performance Analysis](./73_Training_Performance_Analysis.md)


---

### Step 1: Turn the fixed training baseline into strategy candidate experiments
This project receives the training performance baseline and the capacity hypothesis within it, fixes the model, data, and update process, and changes only where the activations required by the backward pass are saved and how they are restored. The final deliverable also includes strategy measurements, candidate selection under budget thresholds, and threshold sensitivity.

| Input asset | Project operation | Evidence and deliverable |
|:---|:---|:---|
| Training performance baseline | Check the model, data, precision, batch, sequence length, and update configuration | A traceable common training task |
| Activation strategy candidates | Run full saving, selective recomputation, host offload, and the hybrid strategy separately | Real execution records for each strategy |
| Paired measurement protocol | Unify warmup, repeat count, random seed, and measurement boundaries | Peak memory, training-step time, throughput, and loss |
| Candidate gate | Check failures, quality, memory gains, and throughput retention | Candidate reports of `accept`, `tune`, or `reject` |



![76 how training activations are saved and their costs](../public/02_PyTorch_Algorithms/76_strategy_lifecycle.svg)

### Step 2: Distinguish the lifecycle of saving, recomputation, and transfer
The four candidates change the lifecycle of activations between the end of the forward pass and their use in the backward pass. Full saving trades capacity for direct reading; selective recomputation reduces the amount saved but adds forward computation; host offload turns capacity pressure into transfer and synchronization; the hybrid strategy introduces both recomputation and transfer. When comparing, you must prove that the declared path actually takes effect.

| Strategy | Activation state after the forward pass | Restoration action before the backward pass | Main cost |
|:---|:---|:---|:---|
| Full saving | Activations stay in device memory | Direct reading | Capacity usage |
| Selective recomputation | Keep only boundary inputs or part of the activations | Re-execute the selected forward region | Extra computation |
| Host offload | Saved tensors move to host memory | Move them back to the device and wait for availability | Transfer and synchronization |
| Hybrid strategy | Some activations are discarded, some move to the host | Recomputation and transfer restore them together | Computation, transfer, and scheduling |

### Step 3: Metrics and project decision
The scheme with the lowest memory is not necessarily the most worth adopting. First confirm that the training task and execution path are comparable, then judge candidates jointly by peak memory, training-step time, throughput, loss, and failure status; finally check whether the choice still holds after the budget threshold changes.

| Metric | Meaning | Used to judge |
|:---|:---|:---|
| peak allocated | The memory peak actually reached by tensors | Observe memory gains |
| peak reserved | The memory peak reserved by the allocator | Observe cache and fragmentation effects |
| step time / samples/s | The time cost of recomputation, transfer, and synchronization | Observe throughput loss |
| val loss / OOM | Training quality and runnability | Filter out unacceptable schemes |
| Execution path | Evidence of recomputation activity, host saving, and transfer | Exclude candidates that claim to be enabled but actually fall back |
| Decision rule | No hard failure and no missing key evidence, quality meets the bar, and memory gain and throughput retention are satisfied | Output `accept / tune / reject` |

![76 memory strategy metrics and budget decision](../public/02_PyTorch_Algorithms/76_strategy_decision_flow.svg)

### Step 4: Compare strategies and check whether the budget conclusion is stable

Use the same small network to compare the outputs, losses, and all parameter gradients of baseline, checkpoint, offload, and hybrid, then use fixed measurement samples to check whether a change in the budget threshold changes the strategy choice. The CPU exercise does not measure memory gains; the GPU stage runs the candidate comparison only once, and reuses this batch of results when the thresholds are tightened. No model download or CUDA setup is required.

| Task and purpose | Known conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Bind the experiment identity | An existing baseline, strategy reports, and a fixed training task | Reject comparisons with inconsistent workloads, hardware, or repeat counts | Identity mismatches and duplicate strategies are both detected |
| TODO 2: Build paired evidence | A baseline and candidates that passed the identity check | Preserve failure status and compute memory, throughput, and quality differences | OOM is not faked into a gain, and normal candidates produce complete differences |
| TODO 3: Select scenario candidates | Feasible candidates under each budget scenario | Record the feasible set and select a candidate in memory, throughput order | Tight and loose budgets each get the expected choice |
| TODO 4: Judge conclusion stability | The selected_candidate of each scenario | Distinguish stable, threshold_sensitive, and no_feasible_candidate | Consistent, changed, or empty scenario choices all have tests |


```python
import math
from typing import Dict, List

```


```python
# 4 core TODOs: experiment identity, paired differences, scenario selection, and conclusion stability.
# Threshold scenarios reuse the same batch of measurements and do not run the model again.

def _metrics_are_finite(report: Dict[str, object]) -> bool:
    values = [report.get('peak_memory_mb'), report.get('samples_per_s'), report.get('eval_loss')]
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)

def validate_strategy_experiment(baseline: Dict[str, object], candidates: List[Dict[str, object]]) -> Dict[str, object]:
    """Confirm that the candidates and the baseline belong to the same training task and device conditions."""
    issues = []
    candidate_names = []
    identity_keys = ('workload_id', 'hardware_id', 'repeat_count')
    for candidate in candidates:
        name = candidate.get('name')
        if not isinstance(name, str) or not name:
            issues.append('candidate:missing_name')
            continue
        if name in candidate_names:
            issues.append(f'{name}:duplicate_name')
        candidate_names.append(name)
        for key in identity_keys:
            # ==========================================
            # TODO 1: Check the candidate and baseline identity
            # identity_matches = ???  # bool; the current identity field equals the baseline
            # ==========================================
            raise NotImplementedError('TODO 1：请核对候选身份')
            if not identity_matches:
                issues.append(f'{name}:{key}_mismatch')
        if candidate.get('execution_path_verified') is not True:
            issues.append(f'{name}:execution_path_unverified')
    if not _metrics_are_finite(baseline):
        issues.append('baseline:invalid_metrics')
    return {'is_valid': not issues, 'issues': issues, 'candidate_names': candidate_names}

def build_strategy_pair_evidence(baseline: Dict[str, object], candidates: List[Dict[str, object]]) -> Dict[str, object]:
    """Build candidate differences against a fixed baseline and preserve failed runs."""
    comparisons = []
    counts = {'comparable': 0, 'oom': 0, 'failed': 0, 'invalid': 0}
    for candidate in candidates:
        name = candidate.get('name')
        status = candidate.get('status', 'ok')
        if status in {'oom', 'failed'}:
            counts[status] += 1
            comparisons.append({'name': name, 'status': status})
            continue
        if not _metrics_are_finite(candidate):
            counts['invalid'] += 1
            comparisons.append({'name': name, 'status': 'invalid'})
            continue
        counts['comparable'] += 1
        # ==========================================
        # TODO 2: Compute the candidate differences relative to the baseline
        # memory_saving_mb = ???  # MB; a positive value means the candidate uses less memory
        # throughput_ratio = ???  # unitless; candidate throughput divided by baseline throughput
        # quality_delta = ???  # loss; candidate validation loss minus baseline loss
        # ==========================================
        raise NotImplementedError('TODO 2：请计算配对差异')
        comparisons.append({
            'name': name, 'status': 'comparable',
            'repeat_count': candidate['repeat_count'],
            'execution_path_verified': candidate.get('execution_path_verified') is True,
            'candidate_peak_memory_mb': candidate['peak_memory_mb'],
            'candidate_samples_per_s': candidate['samples_per_s'],
            'candidate_eval_loss': candidate['eval_loss'],
            'memory_saving_mb': memory_saving_mb,
            'throughput_ratio': throughput_ratio,
            'quality_delta': quality_delta,
        })
    return {
        'baseline': baseline, 'comparisons': comparisons,
        'comparable_count': counts['comparable'], 'oom_count': counts['oom'],
        'failed_count': counts['failed'], 'invalid_count': counts['invalid'],
    }

def decide_strategy_sensitivity(evidence: Dict[str, object], scenarios: List[Dict[str, object]]) -> Dict[str, object]:
    """Recompute candidate selection under different budget thresholds and judge conclusion stability."""
    baseline = evidence.get('baseline', {})
    if not scenarios:
        raise ValueError('至少需要一个预算情景')
    options = [{'name': 'baseline', 'status': 'comparable', 'candidate_peak_memory_mb': baseline.get('peak_memory_mb'), 'candidate_samples_per_s': baseline.get('samples_per_s'), 'candidate_eval_loss': baseline.get('eval_loss'), 'execution_path_verified': True}]
    options.extend(item for item in evidence.get('comparisons', []) if item.get('status') == 'comparable' and item.get('execution_path_verified') is True)
    results = []
    for scenario in scenarios:
        required = ('memory_cap_mb', 'min_samples_per_s', 'max_val_loss')
        if any(not isinstance(scenario.get(key), (int, float)) or not math.isfinite(scenario[key]) for key in required):
            raise ValueError(f'预算情景无效: {scenario.get("name")}')
        feasible = [item for item in options if _metrics_are_finite({'peak_memory_mb': item.get('candidate_peak_memory_mb'), 'samples_per_s': item.get('candidate_samples_per_s'), 'eval_loss': item.get('candidate_eval_loss')}) and item['candidate_peak_memory_mb'] <= scenario['memory_cap_mb'] and item['candidate_samples_per_s'] >= scenario['min_samples_per_s'] and item['candidate_eval_loss'] <= scenario['max_val_loss']]
        feasible.sort(key=lambda item: (item['candidate_peak_memory_mb'], -item['candidate_samples_per_s']))
        # ==========================================
        # TODO 3: Select candidates by budget and record the scenario results
        # feasible_names = ???  # list[str]; names of candidates that satisfy all budgets in this scenario
        # selected_candidate = ???  # str | None; the first candidate name after sorting with the skeleton
        # ==========================================
        raise NotImplementedError('TODO 3：请记录预算情景结果')
        results.append({'name': scenario.get('name'), 'feasible_names': feasible_names, 'selected_candidate': selected_candidate})
    selected = [item['selected_candidate'] for item in results]
    # ==========================================
    # TODO 4: Compare the scenario choices and judge conclusion stability
    # sensitivity_status = ???  # stable, threshold_sensitive, or no_feasible_candidate
    # ==========================================
    raise NotImplementedError('TODO 4：请判断预算敏感性')
    return {'status': sensitivity_status, 'scenarios': results}

```


```python
# Test your implementation
def _strategy_fixture():
    """Construct baseline, candidates, and failure records on the same workload and device."""
    baseline = {
        'name': 'baseline', 'workload_id': 'train-b2-s1024', 'hardware_id': 'gpu-a',
        'repeat_count': 5, 'status': 'ok', 'execution_path_verified': True,
        'peak_memory_mb': 11000.0, 'samples_per_s': 8.0, 'eval_loss': 1.06,
    }
    candidates = [
        {**baseline, 'name': 'checkpoint', 'peak_memory_mb': 8200.0, 'samples_per_s': 6.8, 'eval_loss': 1.08},
        {**baseline, 'name': 'offload', 'status': 'oom', 'peak_memory_mb': None, 'samples_per_s': None, 'eval_loss': None},
    ]
    return baseline, candidates

def test_strategy_identity_gate():
    """The same identity passes; device mismatch, duplicate names, and unverified paths are rejected."""
    baseline, candidates = _strategy_fixture()
    assert validate_strategy_experiment(baseline, candidates)['is_valid'] is True
    mismatch = validate_strategy_experiment(baseline, [{**candidates[0], 'hardware_id': 'gpu-b'}])
    assert mismatch['is_valid'] is False
    assert 'checkpoint:hardware_id_mismatch' in mismatch['issues']
    duplicate = validate_strategy_experiment(baseline, [candidates[0], dict(candidates[0])])
    assert 'checkpoint:duplicate_name' in duplicate['issues']
    unverified = validate_strategy_experiment(baseline, [{**candidates[0], 'execution_path_verified': False}])
    assert 'checkpoint:execution_path_unverified' in unverified['issues']

def test_pair_evidence_preserves_failures_and_computes_deltas():
    """Normal candidates produce paired differences; OOM records are only counted and not faked into gains."""
    baseline, candidates = _strategy_fixture()
    evidence = build_strategy_pair_evidence(baseline, candidates)
    checkpoint = next(item for item in evidence['comparisons'] if item['name'] == 'checkpoint')
    assert checkpoint['memory_saving_mb'] == 2800.0
    assert round(checkpoint['throughput_ratio'], 2) == 0.85
    assert round(checkpoint['quality_delta'], 2) == 0.02
    assert evidence['oom_count'] == 1 and evidence['comparable_count'] == 1
    oom = next(item for item in evidence['comparisons'] if item['name'] == 'offload')
    assert oom == {'name': 'offload', 'status': 'oom'}
    invalid = {**candidates[0], 'name': 'invalid', 'eval_loss': float('nan')}
    with_invalid = build_strategy_pair_evidence(baseline, [candidates[0], invalid])
    assert with_invalid['invalid_count'] == 1

def test_budget_sensitivity_changes_selected_candidate():
    """Recompute the choice after tightening the throughput threshold, and identify threshold-sensitive conclusions."""
    baseline, candidates = _strategy_fixture()
    evidence = build_strategy_pair_evidence(baseline, candidates)
    scenarios = [
        {'name': 'reference', 'memory_cap_mb': 12000.0, 'min_samples_per_s': 1.0, 'max_val_loss': 1.1},
        {'name': 'throughput_tighter', 'memory_cap_mb': 12000.0, 'min_samples_per_s': 7.0, 'max_val_loss': 1.1},
    ]
    sensitivity = decide_strategy_sensitivity(evidence, scenarios)
    assert sensitivity['status'] == 'threshold_sensitive'
    assert sensitivity['scenarios'][0]['selected_candidate'] == 'checkpoint'
    assert sensitivity['scenarios'][1]['selected_candidate'] == 'baseline'
    stable = decide_strategy_sensitivity(evidence, [scenarios[0], scenarios[0]])
    assert stable['status'] == 'stable'
    no_feasible = {**scenarios[0], 'name': 'no_feasible', 'min_samples_per_s': 20.0}
    assert decide_strategy_sensitivity(evidence, [no_feasible])['status'] == 'no_feasible_candidate'

test_strategy_identity_gate()
test_pair_evidence_preserves_failures_and_computes_deltas()
test_budget_sensitivity_changes_selected_candidate()

# CPU correctness cell: use a small network to verify the autograd semantics of the four strategies without starting a GPU benchmark.
# The expected output is loss / gradient consistency and saved-tensor observations; do not fill these values into the GPU result table.
import contextlib
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

VALID_STRATEGIES = {'baseline', 'checkpoint', 'offload', 'hybrid'}

def run_cpu_strategy(strategy, observe_saved_tensors=False):
    """Compare outputs, losses, and parameter gradients on a small CPU network."""
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f'未知策略: {strategy}')
    torch.manual_seed(42)
    first = nn.Linear(8, 16)
    second = nn.Linear(16, 4)
    x = torch.randn(2, 8)
    target = torch.randn(2, 4)
    offload_context = (
        torch.autograd.graph.save_on_cpu(pin_memory=False)
        if strategy in {'offload', 'hybrid'} else contextlib.nullcontext()
    )
    saved, unpacked = [], []
    def pack(tensor):
        """Record the shape, size, and device of tensors saved by autograd."""
        saved.append({'shape': tuple(tensor.shape), 'numel': tensor.numel(), 'device': str(tensor.device)})
        return tensor
    def unpack(tensor):
        """Record the tensors retrieved during the autograd backward phase."""
        unpacked.append({'shape': tuple(tensor.shape), 'numel': tensor.numel(), 'device': str(tensor.device)})
        return tensor
    observe_context = (
        torch.autograd.graph.saved_tensors_hooks(pack, unpack)
        if observe_saved_tensors and strategy not in {'offload', 'hybrid'} else contextlib.nullcontext()
    )
    with observe_context:
        with offload_context:
            if strategy in {'checkpoint', 'hybrid'}:
                hidden = checkpoint(first, x, use_reentrant=False)
            else:
                hidden = first(x)
            loss = ((second(hidden) - target) ** 2).mean()
            loss.backward()
    gradients = [parameter.grad.detach().clone() for layer in (first, second) for parameter in layer.parameters()]
    observation = {
        'saved_count': len(saved) if observe_saved_tensors and strategy not in {'offload', 'hybrid'} else None,
        'unpacked_count': len(unpacked) if observe_saved_tensors and strategy not in {'offload', 'hybrid'} else None,
        'saved_numel': sum(item['numel'] for item in saved) if observe_saved_tensors and strategy not in {'offload', 'hybrid'} else None,
        'note': 'save_on_cpu owns the autograd hooks; inspect offload placement with GPU profiling.' if strategy in {'offload', 'hybrid'} else 'saved_tensors_hooks observation',
    }
    return (second(hidden).detach(), loss.detach(), gradients, observation)

baseline_output, baseline_loss, baseline_grads, baseline_observation = run_cpu_strategy('baseline', observe_saved_tensors=True)
assert torch.isfinite(baseline_output).all() and torch.isfinite(baseline_loss).all()
assert baseline_observation['saved_count'] > 0
assert baseline_observation['saved_count'] == baseline_observation['unpacked_count']
print(f"baseline saved tensors: {baseline_observation['saved_count']}, saved elements: {baseline_observation['saved_numel']}")
for strategy in ('checkpoint', 'offload', 'hybrid'):
    output, loss, grads, observation = run_cpu_strategy(strategy, observe_saved_tensors=strategy == 'checkpoint')
    assert torch.isfinite(output).all() and torch.isfinite(loss).all()
    assert torch.allclose(output, baseline_output, atol=1e-6, rtol=1e-5)
    assert torch.allclose(loss, baseline_loss, atol=1e-6, rtol=1e-5)
    assert all(torch.allclose(g, b, atol=1e-6, rtol=1e-5) for g, b in zip(grads, baseline_grads))
    if strategy == 'checkpoint':
        assert observation['saved_count'] > 0
        assert observation['saved_count'] == observation['unpacked_count']
    else:
        assert observation['saved_count'] is None
    print(f'{strategy}: loss/gradient check passed')
try:
    run_cpu_strategy('unknown')
except ValueError:
    pass
else:
    raise AssertionError('未知策略应明确报错')
print('CPU correctness test passed; this does not measure real GPU memory saving.')

```

🛑 **STOP HERE** 🛑

## Reference Code and Analysis

### Code


```python
import math
from typing import Dict, List

def _metrics_are_finite(report: Dict[str, object]) -> bool:
    values = [report.get('peak_memory_mb'), report.get('samples_per_s'), report.get('eval_loss')]
    return all(isinstance(value, (int, float)) and math.isfinite(value) for value in values)

def validate_strategy_experiment(baseline: Dict[str, object], candidates: List[Dict[str, object]]) -> Dict[str, object]:
    issues = []
    candidate_names = []
    identity_keys = ('workload_id', 'hardware_id', 'repeat_count')
    for candidate in candidates:
        name = candidate.get('name')
        if not isinstance(name, str) or not name:
            issues.append('candidate:missing_name')
            continue
        if name in candidate_names:
            issues.append(f'{name}:duplicate_name')
        candidate_names.append(name)
        for key in identity_keys:
            # TODO 1: Check the candidate and baseline identity
            identity_matches = candidate.get(key) == baseline.get(key)
            if not identity_matches:
                issues.append(f'{name}:{key}_mismatch')
        if candidate.get('execution_path_verified') is not True:
            issues.append(f'{name}:execution_path_unverified')
    if not _metrics_are_finite(baseline):
        issues.append('baseline:invalid_metrics')
    return {'is_valid': not issues, 'issues': issues, 'candidate_names': candidate_names}

def build_strategy_pair_evidence(baseline: Dict[str, object], candidates: List[Dict[str, object]]) -> Dict[str, object]:
    comparisons = []
    counts = {'comparable': 0, 'oom': 0, 'failed': 0, 'invalid': 0}
    for candidate in candidates:
        name = candidate.get('name')
        status = candidate.get('status', 'ok')
        if status in {'oom', 'failed'}:
            counts[status] += 1
            comparisons.append({'name': name, 'status': status})
            continue
        if not _metrics_are_finite(candidate):
            counts['invalid'] += 1
            comparisons.append({'name': name, 'status': 'invalid'})
            continue
        counts['comparable'] += 1
        # TODO 2: Compute the candidate differences relative to the baseline
        memory_saving_mb = baseline['peak_memory_mb'] - candidate['peak_memory_mb']
        throughput_ratio = candidate['samples_per_s'] / baseline['samples_per_s']
        quality_delta = candidate['eval_loss'] - baseline['eval_loss']
        comparisons.append({
            'name': name, 'status': 'comparable',
            'repeat_count': candidate['repeat_count'],
            'execution_path_verified': candidate.get('execution_path_verified') is True,
            'candidate_peak_memory_mb': candidate['peak_memory_mb'],
            'candidate_samples_per_s': candidate['samples_per_s'],
            'candidate_eval_loss': candidate['eval_loss'],
            'memory_saving_mb': memory_saving_mb,
            'throughput_ratio': throughput_ratio,
            'quality_delta': quality_delta,
        })
    return {
        'baseline': baseline, 'comparisons': comparisons,
        'comparable_count': counts['comparable'], 'oom_count': counts['oom'],
        'failed_count': counts['failed'], 'invalid_count': counts['invalid'],
    }

def decide_strategy_sensitivity(evidence: Dict[str, object], scenarios: List[Dict[str, object]]) -> Dict[str, object]:
    baseline = evidence.get('baseline', {})
    if not scenarios:
        raise ValueError('至少需要一个预算情景')
    options = [{'name': 'baseline', 'status': 'comparable', 'candidate_peak_memory_mb': baseline.get('peak_memory_mb'), 'candidate_samples_per_s': baseline.get('samples_per_s'), 'candidate_eval_loss': baseline.get('eval_loss'), 'execution_path_verified': True}]
    options.extend(item for item in evidence.get('comparisons', []) if item.get('status') == 'comparable' and item.get('execution_path_verified') is True)
    results = []
    for scenario in scenarios:
        required = ('memory_cap_mb', 'min_samples_per_s', 'max_val_loss')
        if any(not isinstance(scenario.get(key), (int, float)) or not math.isfinite(scenario[key]) for key in required):
            raise ValueError(f'预算情景无效: {scenario.get("name")}')
        feasible = [item for item in options if _metrics_are_finite({'peak_memory_mb': item.get('candidate_peak_memory_mb'), 'samples_per_s': item.get('candidate_samples_per_s'), 'eval_loss': item.get('candidate_eval_loss')}) and item['candidate_peak_memory_mb'] <= scenario['memory_cap_mb'] and item['candidate_samples_per_s'] >= scenario['min_samples_per_s'] and item['candidate_eval_loss'] <= scenario['max_val_loss']]
        feasible.sort(key=lambda item: (item['candidate_peak_memory_mb'], -item['candidate_samples_per_s']))
        # TODO 3: Select scenario candidates
        feasible_names = [item['name'] for item in feasible]
        selected_candidate = feasible[0]['name'] if feasible else None
        results.append({'name': scenario.get('name'), 'feasible_names': feasible_names, 'selected_candidate': selected_candidate})
    selected = [item['selected_candidate'] for item in results]
    # TODO 4: Compare the scenario choices and judge conclusion stability
    sensitivity_status = 'no_feasible_candidate' if any(item is None for item in selected) else 'stable' if len(set(selected)) == 1 else 'threshold_sensitive'
    return {'status': sensitivity_status, 'scenarios': results}

```

### Analysis

#### TODO 1: Check the candidate and baseline identity
If the workload, device, or repeat count differs, the candidate cannot be paired with the baseline; a strategy whose execution path is unverified cannot enter the comparison either. `test_strategy_identity_gate` covers identity mismatch, duplicate names, and unverified paths.

#### TODO 2: Compute the candidate differences relative to the baseline
Memory saving uses "baseline minus candidate", throughput ratio uses "candidate divided by baseline", and the validation loss difference uses "candidate minus baseline". `test_pair_evidence_preserves_failures_and_computes_deltas` checks both the direction of the differences and that OOM is preserved as a failure status.

#### TODO 3: Select scenario candidates
First determine the feasible set by the memory, throughput, and validation loss thresholds of the current scenario, then select a candidate from the sorted set; the baseline also takes part in the comparison. `test_budget_sensitivity_changes_selected_candidate` covers the selection difference under the reference and tightened throughput thresholds.

#### TODO 4: Judge conclusion stability
When each scenario selects the same candidate it is `stable`; when the choice changes it is `threshold_sensitive`; when any scenario has no feasible item it is `no_feasible_candidate`. The same test checks the state caused by a threshold change.
### Step 5 (project experiment): Compare training memory strategies

This experiment has two steps: G0 compares baseline, checkpoint, offload, and hybrid under the fixed AdamW training configuration; G1 uses a momentum-free SGD length ladder to observe activation memory separately. The two steps use the same unique label, and the run order is `prepare → g0 → g1 → close`. `close` reuses the G0 results to recompute the budget scenarios and does not add GPU runs.

| Check item | CPU exercise and tests | GPU experiment and results |
|:---|:---|:---|
| Comparison conditions | Check the task, hardware, repeat count, and failure status | G0 reuses the training configuration from 73, and G1 uses an independent SGD configuration; check same-scope samples separately |
| Strategy semantics | A small network compares the outputs, losses, and all parameter gradients of the four strategies | Measure the memory, throughput, and validation loss of the real model; CPU gradient agreement does not replace verification on the real model |
| Gains and budget | Compute candidate differences and recompute threshold scenarios | The G0 budget conclusion is closed out in 76; G1 forms a separate activation isolation conclusion, and a safety stop does not mean the OOM boundary has been measured |

#### 5.1 Configuration for this run

Runtime environment: `PERF-CUDA-MECHANISM`, single-GPU memory at least 8 GiB; see [Performance Analysis Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart) for environment creation and verification.

Only fill in the label and run stage for this run. After changing the stage, run 5.1–5.6 in order.

| `RUN_STAGE` | Operation | Uses GPU |
| --- | --- | --- |
| `prepare` | Check the fixed configuration and registered results | No |
| `g0` | Repeatedly measure the four complete training strategies | Yes |
| `g1` | Run the length ladder on top of a complete G0 with the same label | Yes |
| `close` | Read G0/G1 and produce scoped conclusions | No |


```python
# ===== Learner configuration: this unit only declares the intent of this run =====
RUN_LABEL = 'replace_with_unique_label'  # Default placeholder; change to a unique label for this run before running g0, and keep it unchanged in later stages.
RUN_STAGE = 'prepare'  # Default prepare only reads and checks; options: prepare / g0 / g1 / close.

```

#### 5.2 Fixed experiment configuration and environment preflight

Check the project path, Python, PyTorch, CUDA, model files, and the fixed input manifest. `prepare` only reads files and does not load the model.


```python
"""Load the fixed project contract and check the runtime environment; do not install dependencies or load the model."""
from pathlib import Path
import hashlib
import json
import os
import sys

# ===== Fixed experiment configuration =====
PROJECT_ID = '76'
SEMANTIC_ID = 'PERF-MEMORY-STRATEGY'
SCHEMA_VERSION = 'training-performance-project/v1'
DECISION_SCHEMA_VERSION = 'memory-strategy-decision/v1'
MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'
MODEL_SOURCE = 'local'
MODEL_CACHE_DIR = 'model_cache'
DTYPE_MODE = 'fp32'
WORKLOAD = 'pressure'
WORKLOADS = {
    'pressure': {'batch_size': 1, 'seq_len': 768, 'warmup': 2, 'iters': 5},
}
BOUNDARY_SEQ_LENS = [1024, 1280, 1536, 1792]
STRATEGIES = ['baseline', 'checkpoint', 'offload', 'hybrid']
SEED = 42
MEMORY_CAP_MB = 11200.0
MIN_SAMPLES_PER_S = 1.0
MAX_VAL_LOSS = None
INPUT_MANIFEST_SCHEMA_VERSION = 'memory-strategy-input-manifest/v1'
INPUT_MANIFEST_RELATIVE_PATH = Path('benchmarks/results/76_input_manifest_rtx5070ti_activation_memory_v1.json')
APPROVED_G0_RELATIVE_PATH = Path('benchmarks/results/76_real_gpu_memory_rtx5070ti_activation_memory_v1.json')
APPROVED_G1_RELATIVE_PATH = Path('benchmarks/results/76_real_gpu_memory_boundary_rtx5070ti_activation_memory_v1.json')
OUTPUT_RELATIVE_PATH = Path(f'benchmarks/results/{PROJECT_ID}_real_gpu_memory_{RUN_LABEL}.json')
BOUNDARY_OUTPUT_RELATIVE_PATH = Path(f'benchmarks/results/{PROJECT_ID}_real_gpu_memory_boundary_{RUN_LABEL}.json')
DECISION_OUTPUT_RELATIVE_PATH = Path(f'benchmarks/results/{PROJECT_ID}_memory_strategy_decision_{RUN_LABEL}.json')

if RUN_STAGE not in {'prepare', 'g0', 'g1', 'close'}:
    raise ValueError("RUN_STAGE 只能是 'prepare'、'g0'、'g1' 或 'close'。")
if RUN_STAGE in {'g0', 'g1', 'close'} and RUN_LABEL == 'replace_with_unique_label':
    raise ValueError('执行或收口前请把 RUN_LABEL 改为本次唯一标签。')
configured_root = os.environ.get('LLM_ALGO_PROJECT_ROOT')
start_dir = Path(configured_root).expanduser().resolve() if configured_root else Path.cwd().resolve()
GPU_PROJECT_ROOT = next(
    (candidate for candidate in (start_dir, *start_dir.parents)
     if (candidate / 'tools/project_runtime.py').is_file()),
    None,
)
if GPU_PROJECT_ROOT is None:
    colab_root = Path('/content/llm-algo-leetcode')
    if (colab_root / 'tools/project_runtime.py').is_file():
        GPU_PROJECT_ROOT = colab_root
if GPU_PROJECT_ROOT is None:
    raise RuntimeError('找不到项目根目录：请设置 LLM_ALGO_PROJECT_ROOT，或先把仓库放到 /content/llm-algo-leetcode。')
os.chdir(GPU_PROJECT_ROOT)
if str(GPU_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(GPU_PROJECT_ROOT))

manifest_path = GPU_PROJECT_ROOT / INPUT_MANIFEST_RELATIVE_PATH
if not manifest_path.is_file():
    raise FileNotFoundError(f'找不到输入清单：{manifest_path}')
input_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
if input_manifest.get('schema_version') != INPUT_MANIFEST_SCHEMA_VERSION:
    raise ValueError('76 输入清单 schema 不匹配')
baseline_entry = input_manifest.get('source_artifacts', {}).get('training_baseline', {})
BASELINE_73_RELATIVE_PATH = Path(baseline_entry.get('path', ''))
baseline_path = GPU_PROJECT_ROOT / BASELINE_73_RELATIVE_PATH
if not baseline_path.is_file():
    raise FileNotFoundError(f'找不到 73 训练基线：{baseline_path}')
if hashlib.sha256(baseline_path.read_bytes()).hexdigest() != baseline_entry.get('sha256'):
    raise ValueError('73 训练基线 SHA256 与输入清单不一致')
print(f'project_root: {GPU_PROJECT_ROOT}')
try:
    import torch
except ImportError:
    print('未检测到 PyTorch；请按维护文档安装匹配的 torch CUDA wheel 后再运行 GPU benchmark。')
else:
    print(f'torch: {torch.__version__}')
    print(f'cuda_build: {torch.version.cuda}; cuda_available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f'gpu: {props.name}; memory_gib: {props.total_memory / 2**30:.1f}')

```

#### 5.3 Comparison contract and result paths

Derive the workload and result paths from the fixed configuration. `prepare` reads the registered results; `g0`, `g1`, and `close` only read the files of the current label, and G1 does not automatically rerun G0.


```python
# Read-only derivation: return to 5.1 when the run intent needs to change.
if WORKLOAD not in WORKLOADS:
    raise ValueError(f'未知 WORKLOAD: {WORKLOAD}')
if not STRATEGIES or 'baseline' not in STRATEGIES:
    raise ValueError('STRATEGIES 必须包含 baseline')
if BOUNDARY_SEQ_LENS != sorted(set(BOUNDARY_SEQ_LENS)) or any(
    length <= WORKLOADS[WORKLOAD]['seq_len'] for length in BOUNDARY_SEQ_LENS
):
    raise ValueError('BOUNDARY_SEQ_LENS 必须严格递增、不能重复，并且全部大于 G0 seq_len')

workload_config = dict(WORKLOADS[WORKLOAD])
BATCH_SIZE = workload_config['batch_size']
SEQ_LEN = workload_config['seq_len']
WARMUP = workload_config['warmup']
ITERS = workload_config['iters']
REPEATS = 3
READ_G0_RELATIVE_PATH = APPROVED_G0_RELATIVE_PATH if RUN_STAGE == 'prepare' else OUTPUT_RELATIVE_PATH
READ_G1_RELATIVE_PATH = APPROVED_G1_RELATIVE_PATH if RUN_STAGE == 'prepare' else BOUNDARY_OUTPUT_RELATIVE_PATH
if RUN_STAGE == 'g1' and (GPU_PROJECT_ROOT / BOUNDARY_OUTPUT_RELATIVE_PATH).is_file():
    raise FileExistsError('同标签 G1 已完成；请改用 close，或更换 RUN_LABEL 后重新实验。')
EXPERIMENT_IDENTITY = {
    'model_id': MODEL_ID, 'workload': WORKLOAD, 'dtype_mode': DTYPE_MODE,
    'strategies': list(STRATEGIES), 'batch_size': BATCH_SIZE, 'seq_len': SEQ_LEN,
    'repeats': REPEATS, 'boundary_seq_lens': list(BOUNDARY_SEQ_LENS), 'seed': SEED,
    'run_label': RUN_LABEL, 'run_stage': RUN_STAGE,
    'read_g0': str(READ_G0_RELATIVE_PATH), 'read_g1': str(READ_G1_RELATIVE_PATH),
}
print(EXPERIMENT_IDENTITY)

```

#### 5.4 Collect strategy measurements

`g0` runs the complete AdamW training comparison; `g1` requires a G0 with the same label and complete repeats, then runs the momentum-free SGD length ladder. Before each longer sequence starts, check the remaining memory first; when the headroom is insufficient, record the safety boundary instead of probing with a real OOM.


```python
# Execute a single GPU stage according to RUN_STAGE; prepare/close do not load the model.
import json
import hashlib
import gc
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

# First locate the repository and add it to sys.path, then import the project tools; this avoids missing tools when opening directly in Colab.
PROJECT_ROOT = Path(os.environ.get('LLM_ALGO_PROJECT_ROOT', Path.cwd())).expanduser().resolve()
if not (PROJECT_ROOT / 'tools/project_runtime.py').is_file():
    colab_root = Path('/content/llm-algo-leetcode')
    if (colab_root / 'tools/project_runtime.py').is_file():
        PROJECT_ROOT = colab_root
    else:
        for candidate in (PROJECT_ROOT, *PROJECT_ROOT.parents):
            if (candidate / 'tools/project_runtime.py').is_file():
                PROJECT_ROOT = candidate
                break
        else:
            raise RuntimeError('找不到项目根目录；请设置 LLM_ALGO_PROJECT_ROOT。')
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from tools.project_runtime import ensure_output_path, resolve_project_root, environment_preflight, runtime_snapshot, save_json_record_once, standard_experiment_config, standard_training_metrics, validate_training_config
from tools.training_memory_runtime import measure_training_run
import importlib
import tools.memory_strategy_runtime as memory_strategy_runtime
importlib.reload(memory_strategy_runtime)  # Jupyter may have cached the shared module from before the upgrade.
from tools.memory_strategy_runtime import (
    summarize_memory_boundary,
    decide_memory_boundary,
    summarize_memory_strategy_candidates,
    decide_memory_strategy_project,
    evaluate_memory_budget_sensitivity,
)

PROJECT_ROOT = resolve_project_root(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
OUTPUT_PATH = PROJECT_ROOT / OUTPUT_RELATIVE_PATH
print(f'项目根目录: {PROJECT_ROOT}')
print(f'结果保存路径: {OUTPUT_PATH}')

if RUN_STAGE in {'g0', 'g1'}:
    import torch
    valid_dtype_modes = {'fp32', 'bf16'}
    valid_strategies = {'baseline', 'checkpoint', 'offload', 'hybrid'}
    if DTYPE_MODE not in valid_dtype_modes:
        raise ValueError(f'DTYPE_MODE 必须是 {sorted(valid_dtype_modes)} 之一，当前为 {DTYPE_MODE!r}')
    if not STRATEGIES or len(set(STRATEGIES)) != len(STRATEGIES) or not set(STRATEGIES).issubset(valid_strategies):
        raise ValueError(f'STRATEGIES 必须是 valid_strategies 的非空子集且不能重复，当前为 {STRATEGIES!r}')
    if MEMORY_CAP_MB <= 0 or MIN_SAMPLES_PER_S < 0:
        raise ValueError('MEMORY_CAP_MB 必须大于 0，MIN_SAMPLES_PER_S 不能小于 0。')
    if REPEATS < 1:
        raise ValueError('REPEATS 必须至少为 1。')
    from tools.model_runtime import resolve_model
    from transformers import AutoConfig, AutoModelForCausalLM

    if WORKLOAD not in WORKLOADS:
        raise ValueError(f'未知 workload: {WORKLOAD}，可选值：{sorted(WORKLOADS)}')
    workload_config = WORKLOADS[WORKLOAD]
    BATCH_SIZE = workload_config['batch_size']
    SEQ_LEN = workload_config['seq_len']
    WARMUP = workload_config['warmup']
    ITERS = workload_config['iters']
    validate_training_config({'batch_size': BATCH_SIZE, 'seq_len': SEQ_LEN, 'warmup': WARMUP, 'iters': ITERS, 'seed': SEED})
    preflight = environment_preflight(torch, required_packages=('transformers',), require_gpu=True, output_path=OUTPUT_PATH)
    print({'environment_preflight': preflight})
    if not preflight['ready']:
        raise RuntimeError('环境预检未通过，请先按 next_actions 修复；没有加载模型。')
    print({'runtime': runtime_snapshot(torch)})
    if not torch.cuda.is_available():
        raise RuntimeError(f'RUN_STAGE={RUN_STAGE!r} 需要 CUDA，但当前 CUDA 不可用。')

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device('cuda')
    baseline_report_path = PROJECT_ROOT / BASELINE_73_RELATIVE_PATH
    if not baseline_report_path.exists():
        raise FileNotFoundError(f'找不到 73 baseline：{baseline_report_path}，请先运行 73 的相同 workload。')
    baseline_report = json.loads(baseline_report_path.read_text(encoding='utf-8'))
    baseline_config = baseline_report.get('config', {})
    expected_baseline = {
        'model_id': MODEL_ID, 'batch_size': BATCH_SIZE, 'seq_len': SEQ_LEN,
        'dtype': 'float32', 'optimizer': 'AdamW', 'workload': WORKLOAD,
        'warmup': WARMUP, 'iters': ITERS,
    }
    if DTYPE_MODE == 'bf16':
        expected_baseline['amp_dtype'] = 'torch.bfloat16'
        if baseline_config.get('mode') != 'bf16_probe':
            raise ValueError('BF16 扩展实验需要 73 的 bf16_probe 报告。')
    mismatches = {
        key: {'baseline': baseline_config.get(key), 'current': value}
        for key, value in expected_baseline.items()
        if baseline_config.get(key) != value
    }
    if mismatches:
        raise ValueError(f'73 与 76 的 workload 口径不一致，请先重跑 73：{mismatches}')
    model_path = resolve_model(MODEL_ID, source=MODEL_SOURCE, cache_dir=MODEL_CACHE_DIR)
    print(f'模型路径: {model_path}')
    model_config = AutoConfig.from_pretrained(model_path)

    def make_inputs(seq_len):
        generator = torch.Generator(device='cpu').manual_seed(SEED + seq_len)
        train_ids = torch.randint(0, model_config.vocab_size, (BATCH_SIZE, seq_len), generator=generator)
        eval_ids = torch.randint(0, model_config.vocab_size, (BATCH_SIZE, seq_len), generator=generator)
        return train_ids, eval_ids

    def strategy_context(name):
        if name in {'offload', 'hybrid'}:
            return torch.autograd.graph.save_on_cpu(pin_memory=False)
        return nullcontext()

    def run_strategy(name, *, seq_len=SEQ_LEN, warmup=WARMUP, iters=ITERS, optimizer_name='adamw'):
        torch.manual_seed(SEED)
        shared_input_ids_cpu, eval_input_ids_cpu = make_inputs(seq_len)
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
        model.config.use_cache = False
        if name in {'checkpoint', 'hybrid'}:
            model.gradient_checkpointing_enable()
        model.to(device).train()
        if optimizer_name == 'adamw':
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        elif optimizer_name == 'sgd':
            optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.0)
        else:
            raise ValueError(f'未知 optimizer_name: {optimizer_name}')
        input_ids = shared_input_ids_cpu.to(device)
        labels = input_ids.clone()
        eval_input_ids = eval_input_ids_cpu.to(device)
        eval_labels = eval_input_ids.clone()

        def train_step():
            optimizer.zero_grad(set_to_none=True)
            with strategy_context(name):
                with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=DTYPE_MODE == 'bf16'):
                    loss = model(input_ids=input_ids, labels=labels).loss
                loss.backward()
            optimizer.step()
            return float(loss.detach().item())

        result = measure_training_run(
            train_step, torch_module=torch, batch_size=BATCH_SIZE,
            warmup=warmup, iters=iters,
        )
        model.eval()
        with torch.no_grad():
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=DTYPE_MODE == 'bf16'):
                eval_loss = float(model(input_ids=eval_input_ids, labels=eval_labels).loss.item())
        result = {
            'name': name,
            'seq_len': seq_len,
            'optimizer': optimizer_name,
            'status': 'ok',
            'step_time_ms': result['step_time_ms'],
            'samples_per_s': result['samples_per_s'],
            'loss': result['loss'],
            'eval_loss': round(eval_loss, 6),
            'peak_memory_mb': result['peak_mem_mb'],
            'peak_reserved_mb': result['peak_reserved_mb'],
        }
        del optimizer, model, input_ids, labels, eval_input_ids, eval_labels
        gc.collect()
        torch.cuda.empty_cache()
        return result

    raw_run_strategy = run_strategy
    def run_strategy(name, *, seq_len=SEQ_LEN, warmup=WARMUP, iters=ITERS, optimizer_name='adamw'):
        try:
            return raw_run_strategy(name, seq_len=seq_len, warmup=warmup, iters=iters, optimizer_name=optimizer_name)
        except torch.cuda.OutOfMemoryError as exc:
            oom_result = {
                'name': name,
                'seq_len': seq_len,
                'optimizer': optimizer_name,
                'status': 'oom',
                'error': str(exc).split('\n')[0],
            }
        gc.collect()  # Release model tensors held by the traceback after leaving the exception scope.
        torch.cuda.empty_cache()
        return oom_result

    def aggregate_strategy_runs(name, runs):
        successful = [item for item in runs if item.get('status') == 'ok']
        if not successful:
            return {**runs[0], 'runs': runs, 'successful_runs': 0, 'oom_runs': len(runs), 'stability': None}
        numeric_keys = ('step_time_ms', 'samples_per_s', 'loss', 'eval_loss', 'peak_memory_mb', 'peak_reserved_mb')
        aggregated = {
            key: round(sum(item[key] for item in successful) / len(successful), 3)
            for key in numeric_keys
        }
        def value_range(key):
            values = [item[key] for item in successful]
            return round(max(values) - min(values), 3)
        stability = {
            'step_time_range_ms': value_range('step_time_ms'),
            'throughput_range_samples_per_s': value_range('samples_per_s'),
            'peak_memory_range_mb': value_range('peak_memory_mb'),
            'successful_runs': len(successful),
            'oom_runs': len(runs) - len(successful),
        }
        status = 'ok' if len(successful) == len(runs) else 'partial_oom'
        return {**successful[0], **aggregated, 'status': status, 'runs': runs, 'successful_runs': len(successful), 'oom_runs': len(runs) - len(successful), 'stability': stability}

    def run_strategy_repeated(name, *, seq_len=SEQ_LEN, repeats=REPEATS, warmup=WARMUP, iters=ITERS, optimizer_name='adamw', first_run=None):
        runs = [] if first_run is None else [first_run]
        runs.extend(run_strategy(name, seq_len=seq_len, warmup=warmup, iters=iters, optimizer_name=optimizer_name) for _ in range(repeats - len(runs)))
        return aggregate_strategy_runs(name, runs)

    # A G0 with the same convention can serve as G1 lineage; completeness only constrains the full-training adoption conclusion.
    g0_reused = False
    g0_complete = False
    existing_g0 = None
    if Path(OUTPUT_PATH).exists():
        try:
            existing_g0 = json.loads(Path(OUTPUT_PATH).read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            existing_g0 = None
    expected_g0_identity = {
        'model_id': MODEL_ID, 'workload': WORKLOAD, 'batch_size': BATCH_SIZE,
        'seq_len': SEQ_LEN, 'mode': DTYPE_MODE, 'optimizer': 'AdamW',
    }
    if existing_g0 is not None:
        if existing_g0.get('run_label') != RUN_LABEL:
            raise ValueError(f'76 结果标签不匹配：{existing_g0.get("run_label")} != {RUN_LABEL}')
        existing_config = existing_g0.get('config', {})
        existing_candidates = existing_g0.get('candidates', [])
        g0_reused = (
            all(existing_config.get(key) == value for key, value in expected_g0_identity.items())
            and [item.get('name') for item in existing_candidates] == STRATEGIES
        )
        g0_complete = g0_reused and all(
            item.get('successful_runs', 0) >= REPEATS for item in existing_candidates
        )
    if RUN_STAGE == 'g1' and not g0_reused:
        raise RuntimeError('G1 要求同一 RUN_LABEL 且口径匹配的 G0；请先设置 RUN_STAGE=\'g0\'。')
    if g0_reused:
        candidates = existing_candidates
        print(f'复用已有 G0：{OUTPUT_PATH}；complete={g0_complete}')
    else:
        candidates = [run_strategy_repeated(name) for name in STRATEGIES]
    budget = {'memory_cap_mb': MEMORY_CAP_MB, 'min_samples_per_s': MIN_SAMPLES_PER_S, 'min_memory_saving_mb': 512.0, 'min_throughput_ratio': 0.70}
    baseline_candidate = next((item for item in candidates if item.get('name') == 'baseline' and item.get('status', 'ok') == 'ok'), None)
    if MAX_VAL_LOSS is None and baseline_candidate is not None:
        max_eval_loss = baseline_candidate['eval_loss'] * 1.02
    elif MAX_VAL_LOSS is None:
        max_eval_loss = float('inf')
    else:
        max_eval_loss = MAX_VAL_LOSS
    quality_floor = {'max_val_loss': round(max_eval_loss, 6)}
    summary = summarize_memory_strategy_candidates(candidates, budget, quality_floor)
    result = {
        'schema_version': SCHEMA_VERSION, 'semantic_id': SEMANTIC_ID,
        'run_mode': 'real_gpu', 'run_label': RUN_LABEL,
        'task': 'task3_training_memory_optimization',
        'g0_reused': g0_reused,
        'environment_preflight': preflight,
        'stage': 'activation_checkpoint_offload_benchmark',
        'source_baseline': str(baseline_report_path.relative_to(PROJECT_ROOT)),
        'source_baseline_sha256': hashlib.sha256(baseline_report_path.read_bytes()).hexdigest(),
        'baseline_validation': {'status': 'matched', 'config': expected_baseline},
        'evidence_level': 'fixed_workload_strategy_smoke' if DTYPE_MODE == 'fp32' else 'bf16_capacity_strategy_smoke',
        'config': {
            'model_id': MODEL_ID, 'workload': WORKLOAD, 'batch_size': BATCH_SIZE, 'seq_len': SEQ_LEN,
            'dtype': 'float32', 'amp_dtype': 'torch.bfloat16' if DTYPE_MODE == 'bf16' else None, 'mode': DTYPE_MODE, 'optimizer': 'AdamW',
            'warmup': WARMUP, 'iters': ITERS, 'strategies': STRATEGIES,
            'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
            'device': torch.cuda.get_device_name(0), 'seed': SEED,
        },
        'budget': budget, 'quality_floor': quality_floor,
        'candidates': candidates, 'summary': summary,
        'repeat_summary': {
            item['name']: {
                'status': item.get('status'),
                'successful_runs': item.get('successful_runs', 0),
                'oom_runs': item.get('oom_runs', 0),
                'stability': item.get('stability'),
            }
            for item in candidates
        },
    }
    result['experiment'] = standard_experiment_config(result['config'])
    result['standard_metrics'] = {item['name']: standard_training_metrics(item) for item in candidates}
    output_path = Path(OUTPUT_PATH)
    if not g0_reused:
        save_json_record_once(output_path, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))

    if RUN_STAGE == 'g1':
        # G1: use momentum-free SGD to isolate activation memory, and apply a safety gate before each longer sequence.
        g1_warmup, g1_iters, g1_repeats = 1, 3, 3
        print('G1 activation isolation baseline: optimizer=SGD, seq_len=', SEQ_LEN)
        g1_base_candidates = [
            run_strategy_repeated(
                name, seq_len=SEQ_LEN, repeats=g1_repeats, warmup=g1_warmup,
                iters=g1_iters, optimizer_name='sgd',
            )
            for name in STRATEGIES
        ]
        g1_baseline_candidate = next(item for item in g1_base_candidates if item.get('name') == 'baseline' and item.get('status') == 'ok')
        g1_quality_floor = {'max_val_loss': round(g1_baseline_candidate['eval_loss'] * 1.02, 6)}
        boundary_records = [{'seq_len': SEQ_LEN, 'source': 'g1_sgd_baseline', 'candidates': g1_base_candidates}]
        total_memory_mb = torch.cuda.get_device_properties(device).total_memory / 2**20
        safety_margin_mb = max(2048.0, total_memory_mb * 0.15)
        admission_checks = []
        boundary_blocked = False
        previous_seq_len = SEQ_LEN
        previous_baseline = next(item for item in g1_base_candidates if item.get('name') == 'baseline')
        for boundary_seq_len in BOUNDARY_SEQ_LENS:
            gc.collect()
            torch.cuda.empty_cache()
            free_memory_mb, _ = torch.cuda.mem_get_info(device)
            free_memory_mb /= 2**20
            projected_peak_mb = previous_baseline['peak_memory_mb'] * boundary_seq_len / previous_seq_len
            safe_process_limit_mb = free_memory_mb - safety_margin_mb
            admitted = projected_peak_mb <= safe_process_limit_mb
            admission_check = {
                'seq_len': boundary_seq_len,
                'status': 'admitted' if admitted else 'blocked',
                'free_memory_mb': round(free_memory_mb, 2),
                'safety_margin_mb': round(safety_margin_mb, 2),
                'safe_process_limit_mb': round(safe_process_limit_mb, 2),
                'projected_peak_mb': round(projected_peak_mb, 2),
                'projection': 'conservative_linear_from_previous_sgd_peak_allocated',
            }
            admission_checks.append(admission_check)
            if not admitted:
                boundary_blocked = True
                print(f'G1 safety stop before seq_len={boundary_seq_len}: {admission_check}')
                break
            print(f'G1 admitted: seq_len={boundary_seq_len}')
            boundary_candidates = [
                run_strategy_repeated(
                    name, seq_len=boundary_seq_len, repeats=g1_repeats,
                    warmup=g1_warmup, iters=g1_iters, optimizer_name='sgd',
                )
                for name in STRATEGIES
            ]
            boundary_records.append({'seq_len': boundary_seq_len, 'source': 'g1_sgd', 'candidates': boundary_candidates})
            previous_baseline = next(item for item in boundary_candidates if item.get('name') == 'baseline')
            if previous_baseline.get('status') != 'ok':
                boundary_blocked = True
                break
            previous_seq_len = boundary_seq_len

        boundary_summary = summarize_memory_boundary(boundary_records, budget, g1_quality_floor)
        boundary_admission = {
            'status': 'completed_with_safety_boundary' if boundary_blocked else 'completed',
            'total_memory_mb': round(total_memory_mb, 2),
            'safety_margin_mb': round(safety_margin_mb, 2),
            'checks': admission_checks,
        }
        boundary_result = {
            'schema_version': SCHEMA_VERSION, 'semantic_id': SEMANTIC_ID,
            'run_mode': 'real_gpu', 'run_label': RUN_LABEL,
            'task': 'task3_training_memory_optimization',
            'stage': 'activation_memory_boundary',
            'source_g0': str(output_path.relative_to(PROJECT_ROOT)),
            'source_g0_sha256': hashlib.sha256(output_path.read_bytes()).hexdigest(),
            'environment_preflight': preflight,
            'status': boundary_admission['status'],
            'evidence_level': 'safe_activation_isolation_length_ladder',
            'config': {
                **result['config'], 'optimizer': 'SGD', 'optimizer_momentum': 0.0,
                'warmup': g1_warmup, 'iters': g1_iters, 'repeats': g1_repeats,
                'seq_lens': [SEQ_LEN, *BOUNDARY_SEQ_LENS],
                'comparison_scope': 'activation_memory_isolation',
            },
            'budget': budget,
            'quality_floor': g1_quality_floor,
            'admission': boundary_admission,
            'length_records': boundary_records,
            'summary': boundary_summary,
            'assessment': decide_memory_boundary(boundary_summary),
        }
        BOUNDARY_OUTPUT_PATH = ensure_output_path(PROJECT_ROOT, BOUNDARY_OUTPUT_RELATIVE_PATH)
        save_json_record_once(BOUNDARY_OUTPUT_PATH, boundary_result)
        print(f'G1 结果保存路径: {BOUNDARY_OUTPUT_PATH}')
        print(json.dumps({'summary': boundary_summary, 'admission': boundary_admission}, ensure_ascii=False, indent=2))
    else:
        print(f'G0 已完成：{OUTPUT_PATH}')
else:
    print(f'跳过 GPU 执行：当前 RUN_STAGE={RUN_STAGE!r}。')

```

#### 5.5 Check the G0/G1 results

Read the G0/G1 files, and check the configuration, repeat count, stability, OOM, and memory safety checks. This unit does not load the model or overwrite files.


```python
import hashlib
result_path = PROJECT_ROOT / READ_G0_RELATIVE_PATH
if not result_path.is_file():
    raise FileNotFoundError(f'找不到 G0 结果：{result_path}')
report = json.loads(result_path.read_text(encoding='utf-8'))
rows = [{
    'strategy': item.get('name'), 'status': item.get('status'),
    'successful_runs': item.get('successful_runs', 0), 'oom_runs': item.get('oom_runs', 0),
    'step_time_ms': item.get('step_time_ms'), 'samples_per_s': item.get('samples_per_s'),
    'peak_memory_mb': item.get('peak_memory_mb'), 'eval_loss': item.get('eval_loss'),
    'stability': item.get('stability'),
} for item in report.get('candidates', [])]
boundary_path = PROJECT_ROOT / READ_G1_RELATIVE_PATH
boundary_report = json.loads(boundary_path.read_text(encoding='utf-8')) if boundary_path.is_file() else None
evidence_review = {
    'g0_path': str(result_path.relative_to(PROJECT_ROOT)),
    'g0_sha256': hashlib.sha256(result_path.read_bytes()).hexdigest(),
    'schema_version': report.get('schema_version'), 'semantic_id': report.get('semantic_id'),
    'run_label': report.get('run_label'), 'config': report.get('config'),
    'candidate_rows': rows, 'summary': report.get('summary'),
    'g1_path': str(boundary_path.relative_to(PROJECT_ROOT)) if boundary_report else None,
    'g1_status': boundary_report.get('status') if boundary_report else 'not_recorded',
    'g1_summary': boundary_report.get('summary') if boundary_report else None,
    'g1_admission': boundary_report.get('admission') if boundary_report else None,
}
def review_strategy_reports(g0, g1):
    """Check the strategy set, raw repeated samples, and the G0/G1 comparison scope."""
    import math
    issues = []
    expected_label = 'rtx5070ti_activation_memory_v1' if RUN_STAGE == 'prepare' else RUN_LABEL
    def check_identity(record, prefix):
        if not isinstance(record, dict):
            issues.append(f'{prefix}:missing_report')
            return {}
        for key, expected in (('schema_version', SCHEMA_VERSION), ('semantic_id', SEMANTIC_ID), ('run_label', expected_label)):
            if record.get(key) != expected:
                issues.append(f'{prefix}:{key}_mismatch')
        return record.get('config') or {}
    def check_candidates(candidates, prefix):
        if not isinstance(candidates, list) or sorted(str(item.get('name')) for item in candidates) != sorted(STRATEGIES):
            issues.append(f'{prefix}:strategy_set_mismatch')
            return False
        complete = True
        for item in candidates:
            runs = item.get('runs', [])
            if not isinstance(runs, list):
                issues.append(f'{prefix}:{item.get("name")}:invalid_runs')
                complete = False
                continue
            successful = [run for run in runs if run.get('status') == 'ok']
            if item.get('successful_runs') != len(successful):
                issues.append(f'{prefix}:{item.get("name")}:repeat_count_mismatch')
            complete &= item.get('status') == 'ok' and len(successful) >= REPEATS
            for row in ([item] if item.get('status') == 'ok' else []) + successful:
                for key in ('step_time_ms', 'samples_per_s', 'peak_memory_mb', 'eval_loss'):
                    value = row.get(key)
                    if type(value) not in (int, float) or not math.isfinite(value) or (key != 'eval_loss' and value <= 0):
                        issues.append(f'{prefix}:{item.get("name")}:invalid_{key}')
        return complete
    c0 = check_identity(g0, 'g0')
    c1 = check_identity(g1, 'g1')
    for key in ('model_id', 'workload', 'batch_size', 'seq_len', 'dtype', 'seed', 'device', 'torch', 'torch_cuda'):
        if c0.get(key) is None or c0.get(key) != c1.get(key):
            issues.append(f'comparison_identity_mismatch:{key}')
    for key, value in (('model_id', MODEL_ID), ('workload', WORKLOAD), ('batch_size', BATCH_SIZE), ('seq_len', SEQ_LEN), ('seed', SEED)):
        if c0.get(key) != value:
            issues.append(f'g0:config_mismatch:{key}')
    if c0.get('optimizer') != 'AdamW':
        issues.append('g0:optimizer_mismatch')
    if (c1.get('optimizer') != 'SGD' or c1.get('optimizer_momentum') != 0.0
            or c1.get('comparison_scope') != 'activation_memory_isolation'):
        issues.append('g1:isolation_scope_mismatch')
    complete = check_candidates(g0.get('candidates'), 'g0')
    if isinstance(g1, dict):
        records = g1.get('length_records')
        if not isinstance(records, list) or not records:
            issues.append('g1:missing_length_records')
        for record in records if isinstance(records, list) else []:
            check_candidates(record.get('candidates'), f'g1:{record.get("seq_len")}')
    return issues, complete

review_issues, g0_complete = review_strategy_reports(report, boundary_report)
evidence_review['issues'] = review_issues
evidence_review['g0_complete'] = g0_complete
evidence_review['g1_ready'] = boundary_report is not None and not review_issues
evidence_review['ready_for_decision'] = not review_issues
print(evidence_review)

```

#### 5.6 Form scoped conclusions

`close` saves the scoped decision and checks the label, schema, G0/G1 files, input manifest, and source hashes.

| Conclusion | Basis | Use |
| --- | --- | --- |
| Full training `accept / tune / reject` | The fixed AdamW training configuration of G0 and the reference thresholds | Written into the 76 close-out asset together with budget sensitivity |
| Activation memory specialty | G1's checkpoint reaches the memory and throughput thresholds within the measured range at `seq_len=1280`; the length boundary is unconfirmed | Do not extrapolate to longer sequences or the full training configuration |
| `measure / tune` | The quality, memory, or throughput thresholds were not all passed | Re-evaluate the test scope under the safety budget or adjust the strategy |

In this run, the run status of the raw G1 record is `blocked`: the memory safety headroom check prevented further testing of longer sequences, testing reached `seq_len=1280`, and the OOM boundary was not measured. checkpoint reaches the memory gain and throughput thresholds only within this measured range; this does not mean the capacity of longer sequences has been verified, nor does it change the top-level full-training conclusion decided by G0.

**Current registered results**

| Field | Registered content |
| --- | --- |
| Project and label | Section 76 checkpoint / offload; `rtx5070ti_activation_memory_v1` |
| Run conditions | RTX 5070 Ti Laptop GPU; G0 is fixed AdamW training, G1 is the Activation isolation length ladder |
| Raw evidence | [G0 strategy comparison](../../benchmarks/results/76_real_gpu_memory_rtx5070ti_activation_memory_v1.json), [G1 boundary experiment](../../benchmarks/results/76_real_gpu_memory_boundary_rtx5070ti_activation_memory_v1.json) |
| Formal evidence | The raw G0 and G1 files record the full-training strategy conclusion and the activation memory specialty conclusion respectively; G1 status is `blocked`, and the specialty threshold conclusion applies only to the measured range |
| Manifest and registration | [Input manifest](../../benchmarks/results/76_input_manifest_rtx5070ti_activation_memory_v1.json); the decision and budget scenarios are written into the 76 close-out asset |
| Conclusion | Top-level `tune`; checkpoint reaches the gain and throughput thresholds within the measured activation memory range, and the length boundary is unconfirmed |

```python
if RUN_STAGE == 'close':
    if not evidence_review['ready_for_decision']:
        raise RuntimeError(f'G0/G1 证据身份复核未通过：{evidence_review}')
    if evidence_review['g0_complete']:
        g0_decision = decide_memory_strategy_project(report['summary'])
        base_budget = report['budget']
        base_quality = report['quality_floor']
        budget_scenarios = [
            {'name': 'reference', 'budget': dict(base_budget), 'quality_floor': dict(base_quality)},
            {'name': 'memory_cap_5pct_tighter', 'budget': {**base_budget, 'memory_cap_mb': base_budget['memory_cap_mb'] * 0.95}, 'quality_floor': dict(base_quality)},
            {'name': 'throughput_floor_10pct_higher', 'budget': {**base_budget, 'min_samples_per_s': base_budget['min_samples_per_s'] * 1.10}, 'quality_floor': dict(base_quality)},
            {'name': 'quality_floor_1pct_tighter', 'budget': dict(base_budget), 'quality_floor': {**base_quality, 'max_val_loss': base_quality['max_val_loss'] * 0.99}},
            {'name': 'combined_tighter', 'budget': {**base_budget, 'memory_cap_mb': base_budget['memory_cap_mb'] * 0.95, 'min_samples_per_s': base_budget['min_samples_per_s'] * 1.10}, 'quality_floor': {**base_quality, 'max_val_loss': base_quality['max_val_loss'] * 0.99}},
        ]
        budget_sensitivity = evaluate_memory_budget_sensitivity(report['candidates'], budget_scenarios)
    else:
        g0_decision = {
            'decision': 'tune',
            'reason': 'g0_incomplete_repeats',
            'next_action': 'rerun_g0_with_a_new_label_after_freeing_gpu_memory',
            'incomplete_candidates': [
                row['strategy'] for row in evidence_review['candidate_rows']
                if row['successful_runs'] < REPEATS
            ],
        }
        budget_sensitivity = {'status': 'not_evaluated', 'reason': 'g0_incomplete_repeats', 'scenario_count': 0, 'results': []}
    if boundary_report is None:
        g1_decision = {'decision': 'not_recorded', 'reason': 'missing_boundary_evidence'}
    elif boundary_report.get('status') == 'blocked' and not boundary_report.get('summary', {}).get('eligible_strategies'):
        g1_decision = {'decision': 'blocked', 'reason': 'safety_headroom_guard', 'next_action': 'keep_last_safe_length_or_use_a_dedicated_gpu'}
    else:
        g1_decision = decide_memory_boundary(boundary_report['summary'])
    g1_decision.setdefault('scope', 'activation_memory_isolation')
    g1_decision.setdefault('promotable_to_full_training', False)
    if boundary_report is not None:
        g1_decision['evidence_status'] = boundary_report.get('status')
        g1_decision['tested_seq_lens'] = boundary_report.get('summary', {}).get('tested_seq_lens', [])
        g1_decision['limitations'] = [
            'optimizer_state_is_intentionally_removed_with_zero_momentum_sgd',
            'result_does_not_establish_adamw_full_training_adoption',
        ]
        if boundary_report.get('status') == 'blocked':
            g1_decision['limitations'].append('length_ladder_stopped_at_the_safety_boundary')
    g1_sha256 = hashlib.sha256(boundary_path.read_bytes()).hexdigest() if boundary_report else None
    decision_asset = {
        'schema_version': 'memory-strategy-decision/v1', 'semantic_id': SEMANTIC_ID,
        'run_label': RUN_LABEL, 'source_g0': evidence_review['g0_path'],
        'source_g0_sha256': evidence_review['g0_sha256'], 'source_g1': evidence_review['g1_path'],
        'source_g1_sha256': g1_sha256,
        'top_level_decision_scope': 'full_training_adoption',
        'decision': g0_decision,
        'summary': (budget_sensitivity['results'][0]['summary'] if budget_sensitivity.get('results') else report.get('summary', {})),
        'decision_scopes': {
            'full_training_adoption': {**g0_decision, 'scope': 'full_training_adoption'},
            'activation_memory_mechanism': g1_decision,
        },
        'g0_decision': g0_decision, 'g1_decision': g1_decision,
        'budget_sensitivity': budget_sensitivity,
    }
    decision_output_path = PROJECT_ROOT / DECISION_OUTPUT_RELATIVE_PATH
    if decision_output_path.exists():
        existing_decision = json.loads(decision_output_path.read_text(encoding='utf-8'))
        if existing_decision != decision_asset:
            raise RuntimeError('同名决策资产内容不一致；请更换 RUN_LABEL，禁止覆盖。')
        decision_status = 'already_complete'
    else:
        save_json_record_once(decision_output_path, decision_asset)
        decision_status = 'written'
    registered_g0_path = PROJECT_ROOT / decision_asset['source_g0']
    registered_g1_path = PROJECT_ROOT / decision_asset['source_g1'] if decision_asset['source_g1'] else None
    registration_receipt = {
        'run_label_matches': decision_asset.get('run_label') == RUN_LABEL,
        'schema_matches': decision_asset.get('schema_version') == 'memory-strategy-decision/v1',
        'top_level_decision_recorded': isinstance(decision_asset.get('decision', {}).get('decision'), str),
        'decision_and_sources_exist': (
            decision_output_path.is_file() and registered_g0_path.is_file()
            and registered_g1_path is not None and registered_g1_path.is_file() and manifest_path.is_file()
        ),
        'source_hashes_match': (
            hashlib.sha256(registered_g0_path.read_bytes()).hexdigest() == decision_asset['source_g0_sha256']
            and registered_g1_path is not None
            and hashlib.sha256(registered_g1_path.read_bytes()).hexdigest() == decision_asset['source_g1_sha256']
        ),
    }
    if not all(registration_receipt.values()):
        raise RuntimeError(f'显存策略登记核对失败：{registration_receipt}')
    print({'status': decision_status, 'saved': str(decision_output_path), 'registration_receipt': registration_receipt, 'decision': decision_asset})
else:
    print(f'跳过决策写入：当前 RUN_STAGE={RUN_STAGE!r}；只有 close 会写入。')

```

---
## Related Reading

- [Training Deep Nets with Sublinear Memory Cost paper](https://arxiv.org/abs/1604.06174)
- [ZeRO-Offload paper](https://arxiv.org/abs/2101.06840)
- [PyTorch activation checkpointing documentation](https://pytorch.org/docs/stable/checkpoint.html)
- [73 Training Performance Analysis](./73_Training_Performance_Analysis.md)
- [74 Profiling-driven end-to-end optimization](./74_Profiling_Driven_End_to_End_Optimization.md)
