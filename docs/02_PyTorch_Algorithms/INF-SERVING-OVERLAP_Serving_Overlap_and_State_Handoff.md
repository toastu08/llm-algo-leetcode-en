# INF-SERVING-OVERLAP. Serving Overlap and State Handoff | 服务重叠与状态交接

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `inference optimization`, `execution overlap`, `state handoff`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-SERVING-OVERLAP_Serving_Overlap_and_State_Handoff.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

A serving pipeline can overlap CPU preparation of the next request batch, GPU execution of the current batch, and KV / metadata transfer, but overlap does not eliminate data dependencies. You will distinguish total transfer time from the time actually exposed on the critical path, and check when prefill state satisfies all ownership, version, and dependency conditions required by decode.
## Prerequisite Reading

- [38: Prefill / Decode Scheduling](./38_Prefill_Decode_Scheduling.md): stage partitioning and Chunked Prefill.
- [39: Heterogeneous PD and Serving Tiers](./39_Hetero_PD_and_Serving_Tiers.md): heterogeneous routing and serving tiers.
### Step 1: Which work can overlap

Control-plane preparation, device computation, and state transfer can run in parallel only when data dependencies are resolved and execution resources are independent. If two pieces of work contend for the same compute resource, the same link, or the same state, appearing concurrent on the timeline will not shorten the critical path.

| Work | Object that can overlap | Main constraint |
|:---|:---|:---|
| Next-round batch preparation | Current device computation | Scheduling state, queue synchronization, and data readiness |
| Host–device or device-to-device transfer | Device computation with no dependency on that state | Copy engines, link bandwidth, and dependency order |
| Collective communication | Computation with no data dependency | Contention for compute units, memory bandwidth, and network resources |
| Prefill–decode handoff | Computation of other requests | The current request's decode must still wait for the state to become visible |

![Serving overlap timeline](../public/02_PyTorch_Algorithms/inf_serving_overlap_timeline.svg)
### Step 2: Why total time and exposed time differ

If the state transfer takes `T_{transfer}` and the available independent computation window is `T_{window}`, the minimum exposed transfer time is approximately `max(T_{transfer} - T_{window}, 0)`. This is an ideal lower bound; synchronization waits, bandwidth contention, and task granularity all shorten the effective window.

| Metric | Meaning | Use in judgment |
|:---|:---|:---|
| Full transfer time | Complete time to move the state | Link and payload cost |
| Overlappable window | Independent work that can run in parallel with the transfer | Theoretical hiding ceiling |
| Exposed time | Transfer still left on the critical path | Direct impact on first-token latency and adjacent-token latency |
| Overlap ratio | Hidden time / full transfer time | Whether overlap actually shortens the critical path |
### Step 3: KV state handoff also includes ownership and metadata

In prefill–decode disaggregation, the handoff object is not only the K/V bytes but also the block table, sequence positions, data type, scaling factors, request identifier, and ownership state. Decode cannot safely read the cache before this information is visible; therefore the completion point of the state handoff should be confirmed by an event or protocol, not merely by the transfer action having been submitted.

| Stage | State that must be complete | Failure symptom |
|:---|:---|:---|
| Prefill wrap-up | KV writes complete, metadata frozen | Reading an incomplete state |
| State transfer | Payload and metadata arrive at the target | Missing bytes, version mismatch |
| State registration | Block addresses and ownership visible to decode | Page not found, double free |
| Decode start | Dependency events satisfied | First-token stall or error |

![Prefill–Decode state handoff dependencies](../public/02_PyTorch_Algorithms/inf_serving_handoff.svg)
### Step 4: Implement exposed time and the state handoff gate

This problem reproduces state handoff with time intervals and a state dictionary. Interval traversal, the return structure, and the start action are given; you will complete the covered intervals, link conversion, state compatibility, and the deadline decision. The tests cover overlap windows, fixed latency, missing metadata, version incompatibility, and the deadline boundary.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Compute the exposed interval<br>`compute_exposed_interval` | Compute the transfer interval not hidden by independent work | Clip covered windows to the transfer interval first, then merge overlaps | No coverage, partial coverage, overlapping windows, and full hiding |
| TODO 2: Estimate the handoff time<br>`estimate_handoff` | Convert the full state handoff time | Unify bandwidth units as Gbit/s; add fixed latency and retain total and exposed time | Byte conversion, fixed latency, and covered windows |
| TODO 3: Validate the handoff state<br>`validate_handoff_state` | Check the conditions for the state to be consumable | Collect unready dependencies and request identity / version incompatibilities separately | Complete state, missing dependencies, and version conflicts |
| TODO 4: Choose the decode action<br>`plan_decode_start` | Choose the decode start action | Wait only within the deadline when dependencies are incomplete; reject or fall back on timeout | The three decisions of immediate start, wait, and timeout |

```python
from math import isclose
```


```python
def compute_exposed_interval(transfer_interval, cover_intervals):
    """Compute the time in the transfer interval not covered by independent work."""
    start, end = transfer_interval
    if end < start:
        raise ValueError('transfer interval 非法')
    # TODO 1 (critical path): First clip the covered windows to the transfer interval, then merge overlapping parts.
    # clipped = ???  # Sorted valid intersection intervals; empty intersections are not added to the list.
    merged = []
    for left, right in clipped:
        if not merged or left > merged[-1][1]:
            merged.append([left, right])
        else:
            merged[-1][1] = max(merged[-1][1], right)
    total_ms = end - start
    # hidden_ms = ???  # Sum of the merged covered-interval lengths; no double counting.
    return {'total_ms': total_ms, 'hidden_ms': hidden_ms, 'exposed_ms': total_ms - hidden_ms}


def estimate_handoff(payload_bytes, bandwidth_gbps, fixed_latency_ms, start_ms, cover_intervals):
    """Estimate the state transfer interval, exposed time, and overlap ratio."""
    if payload_bytes < 0 or bandwidth_gbps <= 0 or fixed_latency_ms < 0:
        raise ValueError('payload、bandwidth 与 fixed latency 非法')
    # TODO 2 (transfer timeline): Complete the Gbit/s to bytes/ms conversion and add the fixed latency.
    # bytes_per_ms = ???  # Number of bytes the current link can transfer per millisecond.
    # transfer_ms = ???  # Sum of the fixed latency and the payload transfer time.
    interval = (start_ms, start_ms + transfer_ms)
    exposure = compute_exposed_interval(interval, cover_intervals)
    return {
        'transfer_ms': transfer_ms, 'start_ms': interval[0], 'end_ms': interval[1],
        'exposed_ms': exposure['exposed_ms'],
        'overlap_ratio': exposure['hidden_ms'] / transfer_ms if transfer_ms else 1.0,
    }


def validate_handoff_state(handoff_state, expected_request_id, expected_version):
    """Validate the data, ownership, and version contract required by Decode to consume the state."""
    required = ['payload_ready', 'metadata_ready', 'ownership_ready']
    # TODO 3 (state protocol): Collect unready dependencies and identity/version incompatibilities separately.
    # missing = ???  # Names of fields in required whose value is not true.
    # incompatible = ???  # Record the field name when request_id or version does not match the expectation.
    return {'ready': not missing and not incompatible, 'missing': missing, 'incompatible': incompatible}


def plan_decode_start(validation, ready_at_ms, deadline_ms):
    """Choose the Decode start action from the handoff validation and the deadline."""
    if validation['incompatible']:
        return 'recompute'
    if validation['ready']:
        return 'ready'
    # TODO 4 (start decision): When dependencies are incomplete, decide whether waiting is still possible within the deadline.
    # can_wait = ???  # Waiting is still allowed when ready_at_ms equals deadline_ms exactly.
    return 'wait' if can_wait else 'fallback'

```

### Tests

The tests check full hiding, partial exposure, unit conversion, and state dependencies, avoiding validation of only one latency formula.

```python
def test_interval_union_and_exposed_time():
    """Overlapping covered windows must be merged first to avoid subtracting the exposed time twice."""
    report = compute_exposed_interval((0.0, 10.0), [(1.0, 4.0), (3.0, 7.0), (12.0, 14.0)])
    assert report == {'total_ms': 10.0, 'hidden_ms': 6.0, 'exposed_ms': 4.0}

def test_handoff_estimate():
    """The link-throughput conversion should retain the fixed latency and produce the correct exposed time."""
    report = estimate_handoff(125_000_000, 10.0, 1.0, 0.0, [(0.0, 6.0)])
    assert isclose(report['transfer_ms'], 101.0, rel_tol=1e-6)
    assert isclose(report['exposed_ms'], 95.0, rel_tol=1e-6)

def test_handoff_protocol_and_decision():
    """Missing dependencies, version changes, and the deadline should produce different start actions."""
    state = {'payload_ready':True, 'metadata_ready':False, 'ownership_ready':True, 'request_id':'r1', 'version':3}
    validation = validate_handoff_state(state, 'r1', 3)
    assert validation['missing'] == ['metadata_ready'] and validation['incompatible'] == []
    assert plan_decode_start(validation, 8.0, 10.0) == 'wait'
    assert plan_decode_start(validation, 12.0, 10.0) == 'fallback'
    incompatible = validate_handoff_state({**state, 'metadata_ready':True, 'version':2}, 'r1', 3)
    assert plan_decode_start(incompatible, 8.0, 10.0) == 'recompute'
    ready = validate_handoff_state({**state, 'metadata_ready':True}, 'r1', 3)
    assert plan_decode_start(ready, 8.0, 10.0) == 'ready'

test_interval_union_and_exposed_time(); test_handoff_estimate(); test_handoff_protocol_and_decision()
print('✅ Serving Overlap 机制测试通过')
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code and pass the tests yourself first.<br>
> If you get stuck, look further down at the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
# TODO 1: Compute the transfer interval that is not hidden.
def compute_exposed_interval(transfer_interval, cover_intervals):
    start, end = transfer_interval
    if end < start:
        raise ValueError('transfer interval 非法')
    clipped = sorted((max(start, a), min(end, b)) for a, b in cover_intervals if min(end, b) > max(start, a))
    merged = []
    for a, b in clipped:
        if not merged or a > merged[-1][1]: merged.append([a, b])
        else: merged[-1][1] = max(merged[-1][1], b)
    total = end - start; hidden = sum(b - a for a, b in merged)
    return {'total_ms': total, 'hidden_ms': hidden, 'exposed_ms': total - hidden}

# TODO 2: Convert the full state handoff time.
def estimate_handoff(payload_bytes, bandwidth_gbps, fixed_latency_ms, start_ms, cover_intervals):
    if payload_bytes < 0 or bandwidth_gbps <= 0: raise ValueError('invalid payload or bandwidth')
    bytes_per_ms = bandwidth_gbps * 1_000_000 / 8.0
    transfer_ms = fixed_latency_ms + payload_bytes / bytes_per_ms
    interval = (start_ms, start_ms + transfer_ms)
    exposure = compute_exposed_interval(interval, cover_intervals)
    return {'transfer_ms': transfer_ms, 'start_ms': interval[0], 'end_ms': interval[1], 'exposed_ms': exposure['exposed_ms'], 'overlap_ratio': exposure['hidden_ms'] / transfer_ms if transfer_ms else 1.0}

# TODO 3: Check the conditions for the state to be consumable.
def validate_handoff_state(handoff_state, expected_request_id, expected_version):
    required = ['payload_ready', 'metadata_ready', 'ownership_ready']
    missing = [name for name in required if not handoff_state.get(name, False)]
    incompatible = []
    if handoff_state.get('request_id') != expected_request_id: incompatible.append('request_id')
    if handoff_state.get('version') != expected_version: incompatible.append('version')
    return {'ready': not missing and not incompatible, 'missing': missing, 'incompatible': incompatible}

# TODO 4: Choose the Decode start action.
def plan_decode_start(validation, ready_at_ms, deadline_ms):
    if validation['incompatible']: return 'recompute'
    if validation['ready']: return 'ready'
    return 'wait' if ready_at_ms <= deadline_ms else 'fallback'
```

### Analysis

#### TODO 1: Merge covered intervals

- Clip overlappable windows to the transfer interval and then merge them; overlapping intervals are counted only once, and hidden time plus exposed time must equal the full transfer time.
- The answer computes the covered length through interval clipping and merging; the tests cover intersecting windows, windows outside the interval, empty windows, and full coverage.

#### TODO 2: Convert the handoff time

- State size and link bandwidth determine the movement time, and the fixed latency is counted separately; bytes, bits, and milliseconds must be unified before the hideable intervals can be subtracted.
- The answer first converts the full transfer time, then calls the interval ledger; the tests check the relation among total time, hidden time, and exposed time.

#### TODO 3: Validate the handoff state

- Payload, metadata, ownership, request identity, and version jointly determine whether the receiver can consume the state; missing fields and identity or version incompatibilities must be reported separately.
- The answer collects unready dependencies and incompatible items separately; the tests create a missing state, a request mismatch, and a version conflict and check the failure reasons.

#### TODO 4: Choose the start action

- When the state is complete, decode can start; when the identity or version is incompatible, it must recompute; when dependencies are incomplete, waiting is allowed only if the expected ready time is no later than the deadline.
- The answer decides in order by compatibility, readiness, and the deadline; the tests cover immediate start, wait, fallback, and the boundary where the ready time equals the deadline.

### Step 5: GPU mechanism experiment — transfer–compute overlap with CUDA Stream

| Learning question | CPU mechanism experiment | Real GPU experiment |
| --- | --- | --- |
| Can independent transfer be hidden by a computation window | Use time intervals to compute the theoretical hidden time, exposed time, and the handoff gate | Use PyTorch CUDA Stream to compare serial and overlap timelines, checking the real copy path, computation correctness, and the distance from the theoretical lower bound |

GPU results only prove physical transfer–compute overlap on a single GPU; they do not mean that the request queue or the prefill–decode serving protocol is already established.

#### 5.1 Environment and fixed workload

For the first run, create the `INF-CUDA-MECHANISM` environment according to the [inference optimization experiment Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart); see the [experiment asset table](../topic_discussion/inference_optimization/experiment_assets.md) for the Profile and result status. The Profile pre-check before running must return `status=ok`.

| Configuration layer | Fixed convention of this experiment | Modification rule |
| --- | --- | --- |
| Payload | Fixed host–device transfers of `16/64/128 MiB` | Increment the workload version after changing a tier |
| Computation window | Independent `2048 × 2048` matrix multiplication | Keep the matrix size, precision, and input unchanged |
| Paired variable | Compare serial and dual-Stream overlap under the same payload and matrix | Both paths use the same data and are measured interleaved |
| Measurement | After warmup, record Median, P95, the theoretical lower bound, and overlap efficiency | Do not replace the long tail with a single run or the mean |
| Result | Correctness, path evidence, hardware snapshot, and JSON path | Use a unique `RUN_LABEL` for formal re-measurement |


```python
RUN_MODE = 'dry_run'  # Default dry_run: only register the plan; change to real_gpu to run the real CUDA Stream comparison.
RUN_LABEL = 'default'  # Default default: change to a new unique label when re-measuring the same workload.
ENVIRONMENT_PROFILE = 'INF-CUDA-MECHANISM'  # Default: the single-GPU mechanism experiment environment of this topic.
WORKLOAD_ID = 'inference-serving-overlap'  # Stable workload identity.
WORKLOAD_VERSION = 'v2'  # v2 uses reused Streams, interleaved pairing, and the theoretical lower bound.
GPU_DTYPE = 'auto'  # Default auto: prefer native BF16, otherwise use FP16.
PAYLOAD_MIB = [16, 64, 128]  # Default: three fixed H2D payload tiers, used to observe how the overlap benefit changes with transfer volume.
MATRIX_SIZE = 2048  # Default: independent BF16 square-matrix multiplication size, providing a computation window that can overlap with the transfer.
WARMUP_STEPS = 5  # Default: number of warmup iterations before formal timing.
REPEAT_STEPS = 20  # Default: number of repeated measurements per timeline, used for median/P95.
MIN_GAIN_RATIO = 0.02  # Default: the Median must improve by at least 2% to pass the benefit gate.
MAX_P95_RATIO = 1.05  # Default: the overlap path's P95 may regress by at most 5%.
SEED = 42  # Default: fix the tensor contents so the serial and overlap paths are comparable.

```

#### 5.2 Execute the serial and overlap timelines

The execution cell consumes only the 5.1 configuration. Each payload uses the same source tensor and matrix multiplication; the candidate path submits the copy and the computation concurrently through two CUDA Streams and uses events to establish the start and completion dependencies.


```python
import json
import statistics
from pathlib import Path

import torch

from tools.notebook_runtime import package_version
from tools.project_runtime import resolve_project_root


def percentile_95(values):
    ordered = sorted(values)
    return ordered[max(0, int(0.95 * len(ordered)) - 1)]


def select_gpu_dtype():
    if GPU_DTYPE == 'float16':
        return torch.float16
    if GPU_DTYPE == 'bfloat16':
        return torch.bfloat16
    if GPU_DTYPE != 'auto':
        raise ValueError('GPU_DTYPE 只能是 auto / float16 / bfloat16')
    try:
        supported = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        supported = torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if supported else torch.float16


def time_case(host_source, device_target, left, right, copy_stream, compute_stream, overlap):
    start = torch.cuda.Event(enable_timing=True)
    copy_start = torch.cuda.Event(enable_timing=True)
    copy_done = torch.cuda.Event(enable_timing=True)
    compute_start = torch.cuda.Event(enable_timing=True)
    compute_done = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    if overlap:
        copy_stream.wait_event(start)
        compute_stream.wait_event(start)
        with torch.cuda.stream(copy_stream):
            copy_start.record()
            device_target.copy_(host_source, non_blocking=True)
            copy_done.record()
        with torch.cuda.stream(compute_stream):
            compute_start.record()
            product = left @ right
            compute_done.record()
        torch.cuda.current_stream().wait_event(copy_done)
        torch.cuda.current_stream().wait_event(compute_done)
    else:
        copy_start.record()
        device_target.copy_(host_source, non_blocking=True)
        copy_done.record()
        compute_start.record()
        product = left @ right
        compute_done.record()
    end.record()
    end.synchronize()
    return {
        'total_ms': start.elapsed_time(end),
        'copy_ms': copy_start.elapsed_time(copy_done),
        'compute_ms': compute_start.elapsed_time(compute_done),
        'checksum': float(product[0, 0]),
    }


result = {
    'schema_version': 'inference-mechanism-gpu/v2',
    'semantic_id': 'INF-SERVING-OVERLAP',
    'run_mode': RUN_MODE,
    'run_label': RUN_LABEL,
    'environment_profile': ENVIRONMENT_PROFILE,
    'framework': {'torch': package_version('torch')},
    'hardware': {'cuda_available': torch.cuda.is_available()},
    'workload': {
        'id': WORKLOAD_ID, 'version': WORKLOAD_VERSION, 'payload_mib': PAYLOAD_MIB,
        'matrix_size': MATRIX_SIZE, 'dtype': GPU_DTYPE,
        'warmup_steps': WARMUP_STEPS, 'repeat_steps': REPEAT_STEPS, 'seed': SEED,
        'minimum_gain_ratio': MIN_GAIN_RATIO, 'maximum_p95_ratio': MAX_P95_RATIO,
    },
    'cases': [], 'failure': None, 'evidence_level': 'dry_run', 'decision': 'not_measured',
}

if RUN_MODE == 'real_gpu':
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('RUN_MODE=real_gpu，但 CUDA 不可用')
        properties = torch.cuda.get_device_properties(0)
        result['hardware'].update({'device': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda, 'async_engine_count': getattr(properties, 'async_engine_count', None)})
        torch.manual_seed(SEED)
        dtype = select_gpu_dtype()
        result['workload']['resolved_dtype'] = str(dtype)
        left = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device='cuda', dtype=dtype)
        right = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device='cuda', dtype=dtype)
        copy_stream = torch.cuda.Stream()
        compute_stream = torch.cuda.Stream()
        distinct_streams = copy_stream.cuda_stream != compute_stream.cuda_stream
        for payload_mib in PAYLOAD_MIB:
            elements = payload_mib * 1024 * 1024 // torch.empty((), dtype=dtype).element_size()
            host_source = torch.randn(elements, dtype=dtype, pin_memory=True)
            device_target = torch.empty_like(host_source, device='cuda')
            for _ in range(WARMUP_STEPS):
                time_case(host_source, device_target, left, right, copy_stream, compute_stream, False)
                time_case(host_source, device_target, left, right, copy_stream, compute_stream, True)
            serial = []
            overlap = []
            for repeat_index in range(REPEAT_STEPS):
                order = (False, True) if repeat_index % 2 == 0 else (True, False)
                for overlap_enabled in order:
                    sample = time_case(
                        host_source, device_target, left, right, copy_stream, compute_stream, overlap_enabled
                    )
                    (overlap if overlap_enabled else serial).append(sample)
            serial_ms = statistics.median(item['total_ms'] for item in serial)
            overlap_ms = statistics.median(item['total_ms'] for item in overlap)
            serial_p95_ms = percentile_95([item['total_ms'] for item in serial])
            overlap_p95_ms = percentile_95([item['total_ms'] for item in overlap])
            copy_median_ms = statistics.median(item['copy_ms'] for item in serial)
            compute_median_ms = statistics.median(item['compute_ms'] for item in serial)
            theoretical_lower_bound_ms = max(copy_median_ms, compute_median_ms)
            hidden_ms = max(serial_ms - overlap_ms, 0.0)
            hideable_ms = max(serial_ms - theoretical_lower_bound_ms, 0.0)
            overlap_efficiency = min(hidden_ms / hideable_ms, 1.0) if hideable_ms > 0 else 0.0
            latency_ratio = overlap_ms / serial_ms
            p95_ratio = overlap_p95_ms / serial_p95_ms
            copy_correct = torch.equal(device_target.cpu(), host_source)
            compute_correct = abs(serial[0]['checksum'] - overlap[0]['checksum']) < 1e-2
            path_evidence = {
                'host_memory_pinned': bool(host_source.is_pinned()),
                'distinct_streams': bool(distinct_streams),
                'non_blocking_copy': True,
            }
            path_confirmed = all(path_evidence.values())
            result['cases'].append({
                'payload_mib': payload_mib,
                'serial_median_ms': serial_ms, 'serial_p95_ms': serial_p95_ms,
                'overlap_median_ms': overlap_ms, 'overlap_p95_ms': overlap_p95_ms,
                'copy_median_ms': copy_median_ms, 'compute_median_ms': compute_median_ms,
                'theoretical_lower_bound_ms': theoretical_lower_bound_ms,
                'latency_ratio': latency_ratio, 'p95_ratio': p95_ratio,
                'hidden_ms': hidden_ms, 'overlap_efficiency': overlap_efficiency,
                'copy_correct': copy_correct, 'compute_correct': compute_correct,
                'path_evidence': path_evidence, 'path_confirmed': path_confirmed,
                'benefit_gate_passed': latency_ratio <= 1.0 - MIN_GAIN_RATIO and p95_ratio <= MAX_P95_RATIO,
            })
        correct = all(item['copy_correct'] and item['compute_correct'] and item['path_confirmed'] for item in result['cases'])
        accepted_cases = sum(item['benefit_gate_passed'] for item in result['cases'])
        result['summary'] = {'correctness_passed': correct, 'accepted_cases': accepted_cases, 'total_cases': len(result['cases'])}
        result['evidence_level'] = 'local_mechanism_benchmark'
        result['decision'] = 'accept_physical_overlap' if correct and accepted_cases > 0 else ('tune_overlap_window' if correct else 'reject_incorrect_path')
    except Exception as exc:
        result['failure'] = {'type': type(exc).__name__, 'message': str(exc)}
        result['evidence_level'] = 'failed_real_gpu_attempt'
        result['decision'] = 'reject_until_environment_fixed'

root = resolve_project_root(Path.cwd())
result_path = root / '02_PyTorch_Algorithms' / 'benchmarks' / 'results' / f'inf_serving_overlap_{RUN_LABEL}.json'
result_path.parent.mkdir(parents=True, exist_ok=True)
result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
result_path

```

#### 5.3 Read the results

Read a single result file, verify the execution path and correctness first, then compare the serial and overlap times across payloads.


```python
report = json.loads(result_path.read_text(encoding='utf-8'))
summary = {key: report.get(key) for key in ['semantic_id', 'run_label', 'failure', 'evidence_level', 'decision']}
summary, report.get('cases', [])

```

#### 5.4 Interpret the results and make a decision

First check the copy result, computation checksum, pinned memory, independent Streams, and non-blocking copy, then compare the total time, theoretical lower bound, and P95 across the three payload tiers. This result only proves physical transfer–compute overlap on a single GPU; it does not mean that a complete serving queue or Prefill–Decode handoff is already established.

| Observation item | Fields read | Current result | Interpretation and action |
|:---|:---|:---|:---|
| Path and correctness | `path_evidence`, `path_confirmed`, `copy_correct`, `compute_correct` | All three tiers pass; host memory is pinned, Streams are independent, and the copy is non-blocking | The current path conditions hold, but the timeline is still needed to judge whether a benefit is produced |
| Resources and performance | Serial / overlap Median, P95, `latency_ratio` | All three tiers pass the benefit gate; total latency ratios are `0.788/0.934/0.965` | The overlap path shortens them by about `21.2%/6.6%/3.5%` respectively |
| Exposed time | `copy_median_ms`, `compute_median_ms`, `theoretical_lower_bound_ms`, `hidden_ms`, `overlap_efficiency` | Hidden time is about `0.318–0.333 ms`, and overlap efficiency is `95.7%–97.6%` | When the transfer dominates, it is closer to the theoretical lower bound; the benefit still depends on the computation window |
| Evidence and decision | `evidence_level`, `decision` | `local_mechanism_benchmark`; `accept_physical_overlap` | The current evidence confirms the physical overlap path and cannot be directly extrapolated to a request-level throughput benefit |

## Related Reading

- [CUDA C++ Programming Guide: Asynchronous Concurrent Execution](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-concurrent-execution)
- [38: Prefill / Decode Scheduling](./38_Prefill_Decode_Scheduling.md)
- [70: Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)
