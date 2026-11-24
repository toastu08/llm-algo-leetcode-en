# 43. Unified Training Memory Ledger | 统一训练内存账本

**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `backward pass`, `training memory`, `lifecycle` | **Audience:** training mechanism learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/43_Unified_Training_Memory_Ledger.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

A training peak is not the mechanical sum of the capacities of all states; it is the overlap of the states that are still resident on the device at some phase. Parameters, activations, gradients, optimizer state, workspace, and communication buffers have different production and release times; only by placing them on the same training timeline can you explain why the peak occurs.

Gradient accumulation, checkpointing, and offload change gradient retention, activation saving, and device residency respectively. This section maps these local changes onto unified lifecycle fields to locate the peak phase and its main contributing objects.

**Keywords:** `lifecycle`, `residency`, `peak overlap`, `working set`

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [problems and tests in Step 4](#mechanism-practice).
- **Framework check:** use [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart), and after finishing Step 4 run the [framework conformance check](#framework-check).

---
## Prerequisite Reading

First understand how gradient accumulation extends the gradient retention window, how checkpointing changes the way activations are saved, and how offload changes the device on which activations reside, then put these local changes back on the unified timeline.

- [11. Gradient Accumulation](./11_Gradient_Accumulation.md)
- [19. Activation Checkpointing](./19_Activation_Checkpointing.md)
- [42. Activation Offload](./42_Activation_Offload.md)

## Step 1: When training state is created and released

A training record must state both the capacity of an object and its residency interval. The following describes a steady-state training step: optimizer state is created after the first update and then usually stays resident for a long time from subsequent steps onward; activations, gradients, and the temporary working set cover only part of the phases. An ordinary activation is an intermediate result produced by the forward pass, while saved tensors are the subset that autograd explicitly retains until the backward pass for the local VJP; the $Q/K/V/P$ in Section 10 is the Attention instance of this relationship.

| State | Creation time | Use phase | Release or update time | Lifecycle characteristic |
|:---|:---|:---|:---|:---|
| Parameters / master weights | Model loading | forward, backward, update | End of training | Long-term residency |
| Ordinary activation | forward | Later forward or output | Last consumer finishes | Not necessarily retained until backward |
| saved tensors | Saved by autograd during forward | Corresponding backward VJP | Released after the local backward completes or is recomputed | The subset of activations that truly crosses over into backward |
| gradient | backward | accumulation, update | `zero_grad` | Retained across micro-batches |
| optimizer state | First update | Subsequent update | End of training | Created late, then long-term residency |
| workspace | kernel execution | Current operator | Operator finishes or cache reuse | Short-term residency |
| Communication buffer | collective launch | Synchronization or communication | collective finishes | Resident within the communication window |

![Overview of the training state lifecycle](../public/02_PyTorch_Algorithms/43_unified_memory_overview.svg)

## Step 2: How to compute phase memory from the lifecycle

For each phase, sum only the states that are still resident on the GPU during that phase. Let the capacity of state $j$ be $m_j$ and let its GPU residency indicator during phase $p$ be $I_{j,p}\in\{0,1\}$; then the phase total and the theoretical peak are

$$
M_p=\sum_j m_j I_{j,p},\qquad M_{peak}=\max_p M_p.
$$

$M_p$ answers which states overlap during a given phase, and $M_{peak}$ answers where the theoretical peak occurs. Each state record must express at least the object identity, capacity, resident device, start phase, end phase, and whether it persists across steps for a long time; both the start and end phases count as part of the residency interval. The phase total explains “how many states are still on the device at this moment”, and the contributing objects explain “who forms the peak”. The theoretical ledger does not include extra allocator reservations, unknown workspace, or other processes; these differences still require a GPU memory snapshot or profiler to explain.

| Ledger information | Question it answers | Example |
|:---|:---|:---|
| Object identity and category | Which training state occupies capacity | layer activations / activation |
| Capacity | How much space is occupied on the current resident device | 512 MiB |
| Start and end phases | When the state exists and when it can be released | forward → backward |
| Resident device | Whether the capacity counts toward the GPU or CPU ledger | GPU or CPU |
| Cross-step attribute | Whether the state persists across multiple training steps | Parameters and steady-state optimizer state stay resident long-term |

![Phase capacity and peak overlap](../public/02_PyTorch_Algorithms/43_placement_tradeoff.svg)

## Step 3: Which part of the lifecycle each strategy changes

A strategy can lower the theoretical peak only if it changes the resident objects, the capacities, or the residency intervals during the peak phase. Let a candidate strategy produce a new capacity $m'_j$ and residency indicator $I'_{j,p}$; its theoretical saving is

$$
\Delta M_{peak}=M_{peak}-\max_p\sum_j m'_j I'_{j,p}.
$$

$\Delta M_{peak}>0$ only says that the theoretical peak of the candidate ledger decreased; recomputation, transfer, communication, and numerical costs still need to be measured separately. The following table shows which part of the ledger the common strategies change first.

| Strategy | Lifecycle change | States that stay unchanged | Cost that must be measured separately |
|:---|:---|:---|:---|
| Gradient accumulation | Reduces the activations of a single micro-batch; gradients are retained across multiple micro-batches | Parameters and optimizer state | More forward/backward passes, update frequency |
| Checkpoint | Does not keep the internal activations of some segments for a long time | Parameters, gradients, and optimizer state | backward recomputation time |
| Offload | Moves some activations from GPU to CPU and fetches them back before backward | The training semantics of the state | D2H/H2D, synchronization, and host capacity |
| ZeRO / sharding | Reduces the parameters, gradients, or optimizer state held by a single device | Global parameter update semantics | Communication, rebuild, and synchronization |
| Mixed precision | Changes the bytes per element of some states | The dependency relationships of the states | Numerical stability and hardware path |

<a id="mechanism-practice"></a>

## Step 4: Implement the lifecycle ledger and peak analysis

The problem area first checks whether state records can be placed on the training timeline, then sums GPU residency by phase and finds the peak, and finally compares the peak change between the baseline and candidate ledgers. How a strategy produces a candidate ledger is decided by the upstream mechanism; this section only compares the state changes on the same timeline.

| TODO / function | Mechanism the learner implements | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1 · `validate_state_lifecycle` | Validate the state category, capacity, device, and start/end phases | Capacity is non-negative, phases are valid, and the interval is not inverted | Negative capacity, unknown phase, and inverted interval |
| TODO 2 · `summarize_phase_memory` | Sum the states that are still resident on the GPU in each phase | CPU states do not count toward the GPU peak, and interval endpoints are counted as agreed | Per-phase capacity and active objects |
| TODO 3 · `find_peak_overlap` | Find the peak phase, capacity, and contributing objects | Ties for the peak take the earliest phase, and contributors are sorted by capacity | Peak, tie order, and contributor order |
| TODO 4 · `compare_peak_candidates` | Compare the baseline with multiple candidate ledgers | Each candidate is summarized independently; the saving uses the same theoretical basis | Candidate peak, peak phase, and theoretical saving |


```python
from typing import Dict, List

PHASES = ['load', 'forward', 'loss', 'backward', 'update', 'zero_grad']
VALID_CATEGORIES = {
    'parameter', 'master_weight', 'activation', 'gradient',
    'optimizer_state', 'workspace', 'communication_buffer',
}

```


```python
def validate_state_lifecycle(state: Dict[str, object]) -> None:
    """Validate whether a training state record can be placed on the unified phase timeline."""
    required = {'name', 'category', 'size_mb', 'start_phase', 'end_phase', 'device', 'persistent'}
    missing = sorted(required - set(state))
    if missing:
        raise KeyError(f'状态记录缺少字段: {missing}')

    if not isinstance(state['size_mb'], (int, float)) or isinstance(state['size_mb'], bool):
        raise TypeError('size_mb 必须是数值')
    if float(state['size_mb']) < 0:
        raise ValueError('size_mb 不能为负数')
    if state['category'] not in VALID_CATEGORIES:
        raise ValueError(f"未知状态类别: {state['category']}")
    if state['device'] not in {'cpu', 'gpu'}:
        raise ValueError('device 必须是 cpu 或 gpu')
    if state['start_phase'] not in PHASES or state['end_phase'] not in PHASES:
        raise ValueError('start_phase / end_phase 必须属于统一阶段表')

    # ==========================================
    # TODO 1: Decide whether the lifecycle interval is valid
    # Purpose: guarantee that the start phase of the state is not later than the end phase.
    # phase_order_is_valid = ???  # Compare the positions of start_phase and end_phase in PHASES
    # ==========================================
    raise NotImplementedError('TODO 1：请判断 phase_order_is_valid')
    if not phase_order_is_valid:
        raise ValueError('start_phase 不能晚于 end_phase')
    if not isinstance(state['persistent'], bool):
        raise TypeError('persistent 必须是布尔值')


def summarize_phase_memory(states: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Summarize the states still resident on the GPU and their capacities by training phase."""
    for state in states:
        validate_state_lifecycle(state)

    records = []
    for phase_index, phase in enumerate(PHASES):
        # ==========================================
        # TODO 2: Select the states still resident on the GPU in the current phase
        # Purpose: keep only the objects whose device is gpu and whose lifecycle covers phase_index.
        # active = ???  # List of states participating in the memory summary in the current phase
        # ==========================================
        raise NotImplementedError('TODO 2：请选择 active states')
        records.append({
            'phase': phase,
            'total_mb': sum(float(state['size_mb']) for state in active),
            'active_states': [str(state['name']) for state in active],
            'state_sizes_mb': {str(state['name']): float(state['size_mb']) for state in active},
        })
    return records


def find_peak_overlap(phase_records: List[Dict[str, object]]) -> Dict[str, object]:
    """Return the earliest peak phase, capacity, and contributors sorted by capacity in descending order."""
    if not phase_records:
        raise ValueError('phase_records 不能为空')

    # ==========================================
    # TODO 3: Select the earliest peak record
    # Purpose: use the existing order of PHASES to keep the earliest phase when peaks tie.
    # peak = ???  # Phase record with the largest total_mb
    # ==========================================
    raise NotImplementedError('TODO 3：请选择 peak record')
    sizes = peak.get('state_sizes_mb', {})
    contributors = sorted(sizes, key=lambda name: (-float(sizes[name]), name))
    return {
        'peak_phase': peak['phase'],
        'peak_mb': float(peak['total_mb']),
        'contributors': contributors,
    }


def compare_peak_candidates(
    baseline_states: List[Dict[str, object]],
    candidate_states: Dict[str, List[Dict[str, object]]],
) -> Dict[str, object]:
    """Compare the theoretical peaks of the baseline and multiple candidate ledgers on the same phase basis."""
    if not candidate_states:
        raise ValueError('candidate_states 不能为空')
    baseline_peak = find_peak_overlap(summarize_phase_memory(baseline_states))

    # ==========================================
    # TODO 4: Compare the candidate ledgers with the baseline peak
    # Purpose: summarize each candidate peak in turn and compute baseline_peak - candidate_peak.
    # comparisons = ???  # Mapping from candidate name to peak, phase, and theoretical saving
    # ==========================================
    raise NotImplementedError('TODO 4：请比较 candidate peaks')
    return {'baseline': baseline_peak, 'candidates': comparisons}

```

## Test

```python
# Test design: verify the input contract, phase residency, and peak contributions separately, without using project JSON.

def _sample_states() -> List[Dict[str, object]]:
    return [
        {'name': 'parameters', 'category': 'parameter', 'size_mb': 800.0, 'start_phase': 'load', 'end_phase': 'zero_grad', 'device': 'gpu', 'persistent': True},
        {'name': 'optimizer_state', 'category': 'optimizer_state', 'size_mb': 600.0, 'start_phase': 'load', 'end_phase': 'zero_grad', 'device': 'gpu', 'persistent': True},
        {'name': 'activations', 'category': 'activation', 'size_mb': 300.0, 'start_phase': 'forward', 'end_phase': 'backward', 'device': 'gpu', 'persistent': False},
        {'name': 'gradients', 'category': 'gradient', 'size_mb': 400.0, 'start_phase': 'backward', 'end_phase': 'update', 'device': 'gpu', 'persistent': False},
        {'name': 'forward_workspace', 'category': 'workspace', 'size_mb': 200.0, 'start_phase': 'forward', 'end_phase': 'forward', 'device': 'gpu', 'persistent': False},
        {'name': 'collective_buffer', 'category': 'communication_buffer', 'size_mb': 100.0, 'start_phase': 'backward', 'end_phase': 'backward', 'device': 'gpu', 'persistent': False},
        {'name': 'offloaded_activation', 'category': 'activation', 'size_mb': 250.0, 'start_phase': 'forward', 'end_phase': 'backward', 'device': 'cpu', 'persistent': False},
    ]


def test_lifecycle_contract() -> None:
    """Verify the size, lifecycle, and phase field contract of training state."""
    valid = _sample_states()[0]
    validate_state_lifecycle(valid)
    invalid_states = [
        {**valid, 'size_mb': -1.0},
        {**valid, 'category': 'unknown'},
        {**valid, 'device': 'tpu'},
        {**valid, 'start_phase': 'backward', 'end_phase': 'forward'},
    ]
    for state in invalid_states:
        try:
            validate_state_lifecycle(state)
        except (TypeError, ValueError):
            continue
        raise AssertionError('非法生命周期记录应明确拒绝')


def test_phase_residency() -> None:
    """Verify the residency summary of forward, backward, and update."""
    records = {item['phase']: item for item in summarize_phase_memory(_sample_states())}
    assert records['forward']['total_mb'] == 1900.0
    assert records['backward']['total_mb'] == 2200.0
    assert records['update']['total_mb'] == 1800.0
    assert 'offloaded_activation' not in records['backward']['active_states']
    assert 'activations' not in records['update']['active_states']


def test_peak_overlap() -> None:
    """Verify the peak phase, peak capacity, and main contributing objects."""
    peak = find_peak_overlap(summarize_phase_memory(_sample_states()))
    assert peak['peak_phase'] == 'backward'
    assert peak['peak_mb'] == 2200.0
    assert peak['contributors'] == ['parameters', 'optimizer_state', 'gradients', 'activations', 'collective_buffer']


def test_candidate_peak_comparison() -> None:
    """Verify that candidate ledgers compute peaks and theoretical savings on the same phase basis."""
    baseline = _sample_states()
    checkpoint = [
        {**state, 'end_phase': 'forward'} if state['name'] == 'activations' else dict(state)
        for state in baseline
    ]
    offload = [
        {**state, 'device': 'cpu'} if state['name'] == 'activations' else dict(state)
        for state in baseline
    ]
    report = compare_peak_candidates(baseline, {'checkpoint': checkpoint, 'offload': offload})
    assert report['baseline']['peak_mb'] == 2200.0
    assert report['candidates']['checkpoint'] == {
        'peak_phase': 'forward', 'peak_mb': 1900.0, 'memory_saving_mb': 300.0,
    }
    assert report['candidates']['offload'] == {
        'peak_phase': 'backward', 'peak_mb': 1900.0, 'memory_saving_mb': 300.0,
    }


def run_unified_memory_tests() -> None:
    test_lifecycle_contract()
    test_phase_residency()
    test_peak_overlap()
    test_candidate_peak_comparison()
    print('✅ 生命周期、阶段驻留、峰值重叠与候选对照测试通过')


run_unified_memory_tests()

```

---

🛑 **STOP HERE** 🛑

> Complete the problem area and run the tests first, then view the reference code.

---
## Reference Code and Analysis

### Code


```python
def validate_state_lifecycle(state: Dict[str, object]) -> None:
    """Validate whether a training state record can be placed on the unified phase timeline."""
    required = {'name', 'category', 'size_mb', 'start_phase', 'end_phase', 'device', 'persistent'}
    missing = sorted(required - set(state))
    if missing:
        raise KeyError(f'状态记录缺少字段: {missing}')
    if not isinstance(state['size_mb'], (int, float)) or isinstance(state['size_mb'], bool):
        raise TypeError('size_mb 必须是数值')
    if float(state['size_mb']) < 0:
        raise ValueError('size_mb 不能为负数')
    if state['category'] not in VALID_CATEGORIES:
        raise ValueError(f"未知状态类别: {state['category']}")
    if state['device'] not in {'cpu', 'gpu'}:
        raise ValueError('device 必须是 cpu 或 gpu')
    if state['start_phase'] not in PHASES or state['end_phase'] not in PHASES:
        raise ValueError('start_phase / end_phase 必须属于统一阶段表')
    # TODO 1: Decide whether the lifecycle interval is valid.
    if PHASES.index(state['start_phase']) > PHASES.index(state['end_phase']):
        raise ValueError('start_phase 不能晚于 end_phase')
    if not isinstance(state['persistent'], bool):
        raise TypeError('persistent 必须是布尔值')


def summarize_phase_memory(states: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Summarize the states still resident on the GPU and their capacities by training phase."""
    for state in states:
        validate_state_lifecycle(state)
    records = []
    for phase_index, phase in enumerate(PHASES):
        # TODO 2: Select the states still resident on the GPU in the current phase.
        active = [
            state for state in states
            if state['device'] == 'gpu'
            and PHASES.index(state['start_phase']) <= phase_index <= PHASES.index(state['end_phase'])
        ]
        records.append({
            'phase': phase,
            'total_mb': sum(float(state['size_mb']) for state in active),
            'active_states': [str(state['name']) for state in active],
            'state_sizes_mb': {str(state['name']): float(state['size_mb']) for state in active},
        })
    return records


def find_peak_overlap(phase_records: List[Dict[str, object]]) -> Dict[str, object]:
    """Return the earliest peak phase, capacity, and contributors sorted by capacity in descending order."""
    if not phase_records:
        raise ValueError('phase_records 不能为空')
    # TODO 3: Select the earliest peak record.
    peak = max(phase_records, key=lambda item: float(item['total_mb']))
    sizes = peak.get('state_sizes_mb', {})
    contributors = sorted(sizes, key=lambda name: (-float(sizes[name]), name))
    return {
        'peak_phase': peak['phase'],
        'peak_mb': float(peak['total_mb']),
        'contributors': contributors,
    }


def compare_peak_candidates(
    baseline_states: List[Dict[str, object]],
    candidate_states: Dict[str, List[Dict[str, object]]],
) -> Dict[str, object]:
    """Compare the theoretical peaks of the baseline and multiple candidate ledgers on the same phase basis."""
    if not candidate_states:
        raise ValueError('candidate_states 不能为空')
    baseline_peak = find_peak_overlap(summarize_phase_memory(baseline_states))
    comparisons = {}
    for name, states in candidate_states.items():
        if not name:
            raise ValueError('候选名称不能为空')
        candidate_peak = find_peak_overlap(summarize_phase_memory(states))
        comparisons[name] = {
            'peak_phase': candidate_peak['peak_phase'],
            'peak_mb': candidate_peak['peak_mb'],
            'memory_saving_mb': baseline_peak['peak_mb'] - candidate_peak['peak_mb'],
        }
    return {'baseline': baseline_peak, 'candidates': comparisons}

```

### Analysis

#### TODO 1: Validate the lifecycle interval

The start and end phases must use the same ordered phase table before their order can be compared. A start position later than the end position means the state has no valid residency interval; the interval endpoints are kept closed, meaning the state is available during both the start and end phases.

#### TODO 2: Summarize phase residency

For each phase, select only the objects whose device is GPU and whose lifecycle covers the current phase, then record the total capacity, object names, and individual capacities together. Offloaded states on CPU do not count toward the GPU peak but can still be retained as objects in the complete ledger.

#### TODO 3: Locate the peak and its contributing objects

Phase records are generated in training order, and `max` keeps the first record when capacities tie, so the result corresponds to the earliest peak. Contributors are sorted by capacity in descending order and only serve to explain the source of the theoretical peak; allocator reservations and unknown workspace still need real measurement to fill in.

#### TODO 4: Compare candidate peaks

The baseline and each candidate go through phase summarization and peak location again, and are then subtracted on the same capacity basis. This result only compares the theoretical peaks of the passed-in ledgers; whether a candidate ledger accurately expresses checkpointing, offload, or sharding mechanisms is still the responsibility of the corresponding mechanism page and real experiments.
<a id="framework-check"></a>

## Framework Conformance Check (Optional)

The following uses the same controlled CPU computation to compare this section's lifecycle ledger with the PyTorch profiler: the ledger distinguishes CPU/GPU residency, while the profiler confirms the phase ranges and real memory activity.

| Check target | This section's implementation | Mature framework entry point | Pass condition |
| --- | --- | --- | --- |
| Phase order | forward / backward in `PHASES` | `record_function` phase events | Both phases are recorded, and forward is earlier than backward |
| Device ledger | CPU state does not count toward the GPU phase total | `profile(profile_memory=True)` | The profiler records CPU memory activity, and this section's GPU summary stays zero |
| Object capacity | The `size_mb` capacity field | `numel × element_size` and profiler memory events | The tensor byte count is positive, and the profiler's positive allocation is no less than the tensor's capacity |

```python
from importlib.metadata import version

import torch
from torch.profiler import ProfilerActivity, profile, record_function


def check_memory_ledger_framework_conformance():
    """Check the phase events, CPU memory activity, and this section's device ledger boundary."""
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True, record_shapes=True) as prof:
        with record_function('forward_phase'):
            value = torch.ones((128, 128), requires_grad=True)
            loss = value.square().sum()
        with record_function('backward_phase'):
            loss.backward()

    events = list(prof.events())
    forward_events = [event for event in events if event.name == 'forward_phase']
    backward_events = [event for event in events if event.name == 'backward_phase']
    positive_cpu_bytes = sum(max(int(event.cpu_memory_usage), 0) for event in events)
    tensor_bytes = value.numel() * value.element_size()
    cpu_state = {
        'name': 'profiled_cpu_tensor',
        'category': 'activation',
        'size_mb': tensor_bytes / (1024 ** 2),
        'start_phase': 'forward',
        'end_phase': 'backward',
        'device': 'cpu',
        'persistent': False,
    }
    gpu_records = summarize_phase_memory([cpu_state])
    phase_order_ok = bool(
        forward_events
        and backward_events
        and forward_events[0].time_range.start < backward_events[0].time_range.start
    )
    checks = {
        'phase_ranges_present_and_ordered': phase_order_ok,
        'cpu_memory_activity_reported': positive_cpu_bytes >= tensor_bytes > 0,
        'cpu_state_excluded_from_gpu_ledger': all(record['total_mb'] == 0 for record in gpu_records),
        'backward_gradient_present': value.grad is not None and bool(torch.isfinite(value.grad).all()),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f'框架一致性核对失败：{failed}')
    return {
        'status': 'passed',
        'check_kind': 'framework_conformance',
        'versions': {'torch': version('torch')},
        'checks': checks,
        'tensor_bytes': tensor_bytes,
        'profiled_positive_cpu_bytes': positive_cpu_bytes,
    }


framework_check = check_memory_ledger_framework_conformance()
framework_check
```

## Related Reading

The unified lifecycle ledger is used to explain the source of the peak; the real payoff of a strategy is still left to training performance projects with a fixed workload.

- [PyTorch CUDA Memory Management documentation](https://pytorch.org/docs/stable/notes/cuda.html#cuda-memory-management)
- [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)
- [73. Training Performance Analysis](./73_Training_Performance_Analysis.md)
- [76. Activation Checkpoint / Offload Benchmark](./76_Activation_Checkpoint_Offload_Benchmark.md)
- [Performance Optimization · Training State and Post-Training Resource Ledger](../topic_discussion/performance_optimization/03_training_memory_ledger.md)
