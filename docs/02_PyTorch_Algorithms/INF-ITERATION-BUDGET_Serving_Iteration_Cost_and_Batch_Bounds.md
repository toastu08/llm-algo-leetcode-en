# INF-ITERATION-BUDGET. Serving Iteration Cost and Batch Bounds | Serving 迭代成本与批次容量上界

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `serving`, `batch budget`, `cost model` | **Audience:** readers who understand requests and the KV Cache

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-ITERATION-BUDGET_Serving_Iteration_Cost_and_Batch_Bounds.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Does admitting a few more requests per iteration necessarily give higher throughput? A larger batch may amortize weight reads and launch overhead, and may also increase historical KV reads, so that requests already generating wait longer for their next result. Judging whether a batch can be enlarged requires checking the single-iteration cost and the remaining capacity at the same time.

First string together the input processing, step-by-step generation, and state update within one iteration, then estimate the compute and memory-access times separately. From this you can distinguish "capacity still allows a further increase" from "the increase still meets the latency requirement", and find from a batch sweep the points worth re-measuring.

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [`BASE-CPU`](../guide.md#base-cpu) to run the Step 4 problem and tests.
- **GPU measurement:** before running Step 5, prepare the isolated environment and fixed input as described in its 5.1.

## Prerequisite Reading

First understand request events, how historical KV grows, and why available capacity is not the same as the memory of the whole card.

- [Part 02 · INF-REQUEST-LIFECYCLE: Inference Request Lifecycle](./INF-REQUEST-LIFECYCLE_Inference_Request_Lifecycle.md)
- [Part 01 · 11: KV Cache and Memory Growth](../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.md)
- [Part 02 · 37: KV Cache Lifecycle and Capacity Control](./37_KV_Cache_Lifecycle_and_Capacity_Control.md)
## Step 1: How one iteration selects requests and updates state

The request queue holds newly arrived requests and requests waiting to continue execution; the scheduler combines priority, KV capacity, and this iteration's workload budget to select the requests that actually execute; the execution engine completes one forward pass, sampling, and a state update. Prefill processes input tokens that have not been computed yet, and decode uses the existing KV Cache to advance generation; finished requests exit, and unfinished requests carry their new state into the next iteration.

| Layer | Input | Output of this iteration | Main constraint |
| --- | --- | --- | --- |
| Request queue | New requests, unfinished requests | Candidate set | Arrival pattern, waiting time, priority |
| Scheduler | Candidate set, KV state, budget | Batch executed in this iteration | Sequence slots, token count, KV capacity, and service goal |
| Execution engine | Prefill chunks, decode tokens, and KV | Output distribution, new KV, and completion state | Kernel capability, bandwidth, compute capability, and parallel mode |

![Single-iteration execution loop of inference serving](../public/02_PyTorch_Algorithms/inf_iteration_serving_loop.svg)
## Step 2: How compute, memory access, and unhidden overhead add up

Dividing the workload by the effective rate gives separate estimates of the time needed for compute and for memory access. The basic Roofline intuition is that if the two can overlap sufficiently, one iteration must at least wait for the slower side to finish; scheduling, launch, synchronization, and unhidden communication also lengthen the completion time. This is a cost estimate, not an exact timing formula that holds for any execution trace.

In the expression below, $T_{memory}$ is the byte count divided by the effective bandwidth, and $T_{compute}$ is the floating-point operation count divided by the effective compute capability; both are in milliseconds. $T_{overhead}$ sums every cost not yet counted and not hidden, and the same launch or communication time must not be added twice. Bandwidth uses decimal GB/s and compute uses TFLOP/s; the per-token compute amount is an estimate for the current shape and must be re-estimated after the attention context changes.

$$T_{iter} \approx \max(T_{memory}, T_{compute}) + T_{overhead}$$

| Cost item | What must be counted in this iteration | Change as the batch or context grows |
| --- | --- | --- |
| Weight reads | The total bytes of weight reads, actual or estimated, in this iteration | More tokens may amortize them together, but they are not guaranteed to be read only once physically |
| Historical KV reads | The total context length of the requests participating in this iteration and the KV bytes per token | Growth in context and request count both raise the read volume |
| New KV writes | The added state corresponding to input processing and generation progress in this iteration | Grows with the number of positions processed in this iteration |
| Compute amount | The floating-point operation count under the current model and shape | May shift from memory-bound to compute-bound |
| Exposed overhead | Preparation, launch, synchronization, and so on that are not hidden by compute or transfer | Must be measured or estimated separately; not removed automatically by the bandwidth formula |

## Step 3: How five kinds of bounds jointly limit the batch

Sequence slots limit the number of active requests, KV capacity limits historical state, and this iteration's token budget limits the work of one forward pass; the latency goal and the execution backend may also impose smaller bounds. The service-level objective (SLO) specifies the acceptable latency or success rate; the batch upper bound that satisfies it must come from a measurement under the corresponding load or from an external estimate, and cannot be computed from the capacity formula alone for a request's first-token or tail latency.

Taking the minimum of the bounds is a way to check these necessary conditions; it does not guarantee that any request mix can actually execute. The KV estimate here assumes that requests have the same context and reserved generation length and store their state independently; shared prefixes, block rounding, and workspace must be counted separately. When scanning the batch upward, stop at the first latency violation or adjacent throughput gain below the threshold and keep the previous rung; this is a conservative screening, not a search for the global optimum of a non-monotonic curve.

| Bound | Required input | How to read a zero bound |
| --- | --- | --- |
| Sequence slots | The number of requests that can be managed at the same time | No free admission slot |
| KV capacity | Available bytes, state per token, context and reserved output length | Cannot reserve enough state for one request |
| Single-iteration tokens | The total budget of this iteration, the work per request in this iteration | The current budget is insufficient to execute one request |
| Latency goal | A batch bound already confirmed for the current load | Currently no batch satisfies the goal |
| Execution backend | The supported range of kernels, execution graphs, and shapes | The current path cannot execute this candidate |

![Five capacity bounds of a serving batch](../public/02_PyTorch_Algorithms/inf_iteration_bounds.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement iteration cost, batch bounds, and the operating knee

This problem builds a teaching cost ledger from explicit byte counts, FLOPs, and the hardware's effective bandwidth and compute capability, and merges the slot, KV, token, SLO, and backend bounds. The problem area already provides the field conventions; you will complete the iteration lower bound, the constraint merge, and the throughput-latency knee judgment. The tests cover the dominant cost, KV shrinkage caused by context, multiple tied constraints, and SLO violations.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Estimate the single-iteration cost<br>`estimate_iteration_cost` | Estimate the compute and memory-access lower bounds of one iteration | Unit conversions are consistent; the iteration time is determined by compute, memory access, and exposed overhead | Compute-bound, memory-bound, and invalid bandwidth |
| TODO 2: Merge the batch bounds<br>`compute_batch_bounds` | Merge the five kinds of batch bounds | Keep the smallest hard bound and all tied constraints | Single, tied, zero-bound, and invalid input |
| TODO 3: Select the operating knee<br>`select_operating_knee` | Select the operating knee from the batch sweep | Stop at the first latency violation or adjacent throughput gain below the threshold | Saturation, violation, a single point, and a non-monotonic curve |

```python
from math import isclose, isfinite
from typing import Dict, List, Sequence

```


```python
def estimate_iteration_cost(
    weight_bytes: int,
    kv_bytes_per_token: int,
    active_context_tokens: Sequence[int],
    scheduled_prefill_tokens: int,
    scheduled_decode_tokens: int,
    flops_per_token: float,
    effective_bandwidth_gbps: float,
    effective_compute_tflops: float,
    exposed_overhead_ms: float = 0.0,
) -> Dict[str, float]:
    """Estimate the memory-access and compute lower bounds and the exposed total time of one iteration."""
    values = [weight_bytes, kv_bytes_per_token, scheduled_prefill_tokens, scheduled_decode_tokens, flops_per_token]
    if any(value < 0 for value in values) or effective_bandwidth_gbps <= 0 or effective_compute_tflops <= 0 or exposed_overhead_ms < 0:
        raise ValueError('成本输入不得为负，硬件有效速率必须为正')
    if any(type(tokens) is not int or tokens < 0 for tokens in active_context_tokens):
        raise ValueError('上下文长度必须为非负整数')
    if not all(isfinite(value) for value in values + [effective_bandwidth_gbps, effective_compute_tflops, exposed_overhead_ms]):
        raise ValueError('成本与有效速率必须是有限数值')
    scheduled_tokens = scheduled_prefill_tokens + scheduled_decode_tokens
    if scheduled_tokens <= 0:
        raise ValueError('成本估算需要一个非空执行迭代')
    kv_read_bytes = kv_bytes_per_token * sum(active_context_tokens)
    kv_write_bytes = kv_bytes_per_token * scheduled_tokens
    total_flops = flops_per_token * scheduled_tokens
    # TODO 1 (iteration cost): Convert the memory-access and compute lower bounds and identify the dominant term.
    raise NotImplementedError("请完成 TODO 1：memory_bytes、memory_ms、compute_ms 与 dominant")
    # memory_bytes = ???  # Total bytes of weight reads, historical KV reads, and new KV writes.
    # memory_ms = ???  # Milliseconds converted at the effective memory bandwidth.
    # compute_ms = ???  # Milliseconds converted at the effective compute throughput.
    # dominant = ???  # The larger resource side of memory_ms and compute_ms.
    return {
        'scheduled_tokens': scheduled_tokens, 'memory_bytes': memory_bytes,
        'kv_read_bytes': kv_read_bytes, 'kv_write_bytes': kv_write_bytes,
        'total_flops': total_flops, 'memory_ms': memory_ms, 'compute_ms': compute_ms,
        'exposed_overhead_ms': exposed_overhead_ms,
        'iteration_ms': max(memory_ms, compute_ms) + exposed_overhead_ms,
        'dominant': dominant,
    }


def compute_batch_bounds(
    max_num_seqs: int,
    available_kv_bytes: int,
    kv_bytes_per_token: int,
    context_tokens_per_request: int,
    reserved_output_tokens: int,
    max_num_batched_tokens: int,
    scheduled_tokens_per_request: int,
    slo_batch_limit: int,
    backend_batch_limit: int,
) -> Dict[str, object]:
    """Compute the five kinds of batch bounds and the final binding constraint."""
    positive = [kv_bytes_per_token, scheduled_tokens_per_request]
    nonnegative = [max_num_seqs, available_kv_bytes, context_tokens_per_request, reserved_output_tokens,
                   max_num_batched_tokens, slo_batch_limit, backend_batch_limit]
    if any(type(value) is not int for value in positive + nonnegative):
        raise ValueError('容量、长度与批次上界必须为整数')
    if any(value <= 0 for value in positive) or any(value < 0 for value in nonnegative):
        raise ValueError('容量与上界不能为负，每词元字节数和单请求工作量必须为正')
    if context_tokens_per_request + reserved_output_tokens <= 0:
        raise ValueError('每请求的上下文与预留输出总长度必须为正')
    kv_per_request = kv_bytes_per_token * (context_tokens_per_request + reserved_output_tokens)
    # TODO 2 (batch bounds): Merge the five kinds of bounds and keep all tied constraints.
    raise NotImplementedError("请完成 TODO 2：limits、final_limit 与 binding_constraints")
    # limits = ???  # Five non-negative integer bounds: slot, kv, token, slo, backend.
    # final_limit = ???  # The minimum of all bounds.
    # binding_constraints = ???  # All constraint names equal to final_limit.
    return {
        'limits': limits, 'final_limit': final_limit,
        'binding_constraints': binding_constraints,
        'kv_bytes_per_request': kv_per_request,
    }


def select_operating_knee(
    records: Sequence[Dict[str, float]],
    max_iteration_ms: float,
    min_relative_throughput_gain: float = 0.10,
) -> Dict[str, object]:
    """Select, in a sweep that meets the latency gate, the batch just before throughput starts to saturate."""
    if not records or not isfinite(max_iteration_ms) or max_iteration_ms <= 0 or not isfinite(min_relative_throughput_gain) or min_relative_throughput_gain < 0:
        raise ValueError('记录与阈值必须有效')
    batches = [row['batch'] for row in records]
    if any(type(batch) is not int or batch <= 0 for batch in batches) or len(set(batches)) != len(batches):
        raise ValueError('批量必须为不重复的正整数')
    if any(not isfinite(row['throughput']) or row['throughput'] <= 0 or not isfinite(row['iteration_ms']) or row['iteration_ms'] < 0 for row in records):
        raise ValueError('吞吐必须为有限正数，迭代时间必须为有限非负数')
    ordered = sorted(records, key=lambda item: item['batch'])
    selected = None
    reason = 'largest_valid_batch'
    previous = None
    for record in ordered:
        if record['iteration_ms'] > max_iteration_ms:
            reason = 'slo_violation'
            break
        if previous is not None:
            # TODO 3 (operating knee): Compute the adjacent throughput gain and judge whether saturation has occurred.
            raise NotImplementedError("请完成 TODO 3：relative_gain 与 throughput_saturated")
            # relative_gain = ???  # Gain ratio relative to the previous throughput.
            # throughput_saturated = ???  # True when the gain is strictly below the given threshold.
            if throughput_saturated:
                reason = 'throughput_saturation'
                break
        selected = record
        previous = record
    if selected is None:
        raise ValueError('没有 batch 满足延迟约束')
    return {'selected_batch': selected['batch'], 'selected_record': dict(selected), 'stop_reason': reason}

```

## Tests

The tests locate the dominant cost term, the capacity bounds, and the operating knee separately; the CPU results verify mechanism relationships and do not represent real backend throughput.

```python
def _expect_value_error(call):
    """Verify that invalid input raises ValueError explicitly, without swallowing assertion errors."""
    try:
        call()
    except ValueError:
        return
    raise AssertionError('应拒绝非法输入')


def test_iteration_cost():
    """Verify the byte, FLOPs, and millisecond conversions and the two dominant terms."""
    result = estimate_iteration_cost(1_000_000_000, 1_000, [100, 200], 16, 4, 1e9, 100.0, 10.0, 0.2)
    assert result['scheduled_tokens'] == 20
    assert result['memory_bytes'] == 1_000_320_000
    assert isclose(result['memory_ms'], 10.0032)
    assert isclose(result['compute_ms'], 2.0)
    assert isclose(result['iteration_ms'], 10.2032) and result['dominant'] == 'memory'
    compute = estimate_iteration_cost(1_000, 1, [1], 0, 1, 1e12, 100.0, 1.0)
    assert compute['dominant'] == 'compute' and compute['iteration_ms'] == 1000.0
    _expect_value_error(lambda: estimate_iteration_cost(1, 1, [], 1, 0, 1, 0, 1))
    _expect_value_error(lambda: estimate_iteration_cost(1, 1, [-1], 1, 0, 1, 1, 1))
    _expect_value_error(lambda: estimate_iteration_cost(1, 1, [], 0, 0, 1, 1, 1))
    _expect_value_error(lambda: estimate_iteration_cost(1, 1, [], 1, 0, float('nan'), 1, 1))


def test_batch_bounds():
    """Verify context growth, tied bottlenecks, zero capacity, and zero reserved output."""
    short = compute_batch_bounds(64, 64_000_000, 1_000, 1_000, 100, 128, 1, 48, 64)
    long = compute_batch_bounds(64, 64_000_000, 1_000, 8_000, 100, 128, 1, 48, 64)
    assert short['final_limit'] == 48 and short['binding_constraints'] == ['slo']
    assert long['limits']['kv'] < short['limits']['kv']
    tied = compute_batch_bounds(8, 80_000, 1_000, 9, 1, 8, 1, 8, 8)
    assert tied['final_limit'] == 8
    assert set(tied['binding_constraints']) == {'slot', 'kv', 'token', 'slo', 'backend'}
    zero = compute_batch_bounds(8, 0, 1_000, 9, 0, 8, 1, 8, 8)
    assert zero['final_limit'] == 0 and zero['binding_constraints'] == ['kv']
    assert zero['kv_bytes_per_request'] == 9_000
    _expect_value_error(lambda: compute_batch_bounds(8, -1, 1, 1, 0, 8, 1, 8, 8))
    _expect_value_error(lambda: compute_batch_bounds(8, 8, 1, 0, 0, 8, 1, 8, 8))


def test_operating_knee():
    """Verify saturation, latency violation, a single point, and the conservative stop rule."""
    records = [{'batch': 4, 'throughput': 100.0, 'iteration_ms': 8.0},
               {'batch': 8, 'throughput': 180.0, 'iteration_ms': 11.0},
               {'batch': 16, 'throughput': 190.0, 'iteration_ms': 18.0}]
    assert select_operating_knee(records, 25.0)['selected_batch'] == 8
    assert select_operating_knee(records, 25.0)['stop_reason'] == 'throughput_saturation'
    assert select_operating_knee(records[:2], 25.0)['selected_batch'] == 8
    assert select_operating_knee(records[:1], 25.0)['selected_batch'] == 4
    assert select_operating_knee(records, 9.0)['stop_reason'] == 'slo_violation'
    nonmonotonic = [records[0], {'batch': 8, 'throughput': 200.0, 'iteration_ms': 30.0},
                   {'batch': 16, 'throughput': 300.0, 'iteration_ms': 9.0}]
    assert select_operating_knee(nonmonotonic, 10.0)['selected_batch'] == 4
    _expect_value_error(lambda: select_operating_knee(records, 1.0))
    _expect_value_error(lambda: select_operating_knee([records[0], records[0]], 25.0))
    _expect_value_error(lambda: select_operating_knee([{'batch': 1, 'throughput': 0.0, 'iteration_ms': 1.0}], 25.0))


test_iteration_cost()
test_batch_bounds()
test_operating_knee()
print('PASS: 迭代成本、五类上界与保守批量扫描测试通过。')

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
# TODO 1: Estimate the compute and memory-access lower bounds of one iteration.
def estimate_iteration_cost(
    weight_bytes: int, kv_bytes_per_token: int, active_context_tokens: Sequence[int],
    scheduled_prefill_tokens: int, scheduled_decode_tokens: int, flops_per_token: float,
    effective_bandwidth_gbps: float, effective_compute_tflops: float, exposed_overhead_ms: float = 0.0,
) -> Dict[str, float]:
    """Estimate the compute and memory-access lower bounds and the exposed overhead of a non-empty iteration; times are in milliseconds."""
    values = [weight_bytes, kv_bytes_per_token, scheduled_prefill_tokens, scheduled_decode_tokens, flops_per_token, effective_bandwidth_gbps, effective_compute_tflops]
    if any(value < 0 for value in values) or effective_bandwidth_gbps <= 0 or effective_compute_tflops <= 0 or exposed_overhead_ms < 0:
        raise ValueError('cost inputs must be non-negative and hardware rates must be positive')
    if any(type(tokens) is not int or tokens < 0 for tokens in active_context_tokens):
        raise ValueError('上下文长度必须为非负整数')
    if not all(isfinite(value) for value in values + [effective_bandwidth_gbps, effective_compute_tflops, exposed_overhead_ms]):
        raise ValueError('成本与有效速率必须是有限数值')
    scheduled_tokens = scheduled_prefill_tokens + scheduled_decode_tokens
    if scheduled_tokens <= 0:
        raise ValueError('成本估算需要一个非空执行迭代')
    kv_read_bytes = kv_bytes_per_token * sum(active_context_tokens)
    kv_write_bytes = kv_bytes_per_token * scheduled_tokens
    memory_bytes = weight_bytes + kv_read_bytes + kv_write_bytes
    total_flops = flops_per_token * scheduled_tokens
    memory_ms = memory_bytes / (effective_bandwidth_gbps * 1e9) * 1e3
    compute_ms = total_flops / (effective_compute_tflops * 1e12) * 1e3
    dominant = 'memory' if memory_ms >= compute_ms else 'compute'
    return {'scheduled_tokens': scheduled_tokens, 'memory_bytes': memory_bytes, 'kv_read_bytes': kv_read_bytes, 'kv_write_bytes': kv_write_bytes, 'total_flops': total_flops, 'memory_ms': memory_ms, 'compute_ms': compute_ms, 'exposed_overhead_ms': exposed_overhead_ms, 'iteration_ms': max(memory_ms, compute_ms) + exposed_overhead_ms, 'dominant': dominant}


# TODO 2: Merge the five kinds of batch bounds.
def compute_batch_bounds(
    max_num_seqs: int, available_kv_bytes: int, kv_bytes_per_token: int, context_tokens_per_request: int,
    reserved_output_tokens: int, max_num_batched_tokens: int, scheduled_tokens_per_request: int,
    slo_batch_limit: int, backend_batch_limit: int,
) -> Dict[str, object]:
    """Compute the five necessary bounds under the assumptions of independent state and same-shaped requests, allowing zero capacity."""
    positive = [kv_bytes_per_token, scheduled_tokens_per_request]
    nonnegative = [max_num_seqs, available_kv_bytes, context_tokens_per_request, reserved_output_tokens,
                   max_num_batched_tokens, slo_batch_limit, backend_batch_limit]
    if any(type(value) is not int for value in positive + nonnegative):
        raise ValueError('容量、长度与批次上界必须为整数')
    if any(value <= 0 for value in positive) or any(value < 0 for value in nonnegative):
        raise ValueError('容量与上界不能为负，每词元字节数和单请求工作量必须为正')
    if context_tokens_per_request + reserved_output_tokens <= 0:
        raise ValueError('每请求的上下文与预留输出总长度必须为正')
    kv_per_request = kv_bytes_per_token * (context_tokens_per_request + reserved_output_tokens)
    limits = {'slot': max_num_seqs, 'kv': available_kv_bytes // kv_per_request, 'token': max_num_batched_tokens // scheduled_tokens_per_request, 'slo': slo_batch_limit, 'backend': backend_batch_limit}
    final_limit = min(limits.values())
    return {'limits': limits, 'final_limit': final_limit, 'binding_constraints': [name for name, limit in limits.items() if limit == final_limit], 'kv_bytes_per_request': kv_per_request}


# TODO 3: Select the operating knee from the batch sweep.
def select_operating_knee(records: Sequence[Dict[str, float]], max_iteration_ms: float, min_relative_throughput_gain: float = 0.10) -> Dict[str, object]:
    """Scan upward and keep the previous rung at the first violation or gain saturation; do not search for the global optimum."""
    if not records or not isfinite(max_iteration_ms) or max_iteration_ms <= 0 or not isfinite(min_relative_throughput_gain) or min_relative_throughput_gain < 0:
        raise ValueError('记录与阈值必须有效')
    batches = [row['batch'] for row in records]
    if any(type(batch) is not int or batch <= 0 for batch in batches) or len(set(batches)) != len(batches):
        raise ValueError('批量必须为不重复的正整数')
    if any(not isfinite(row['throughput']) or row['throughput'] <= 0 or not isfinite(row['iteration_ms']) or row['iteration_ms'] < 0 for row in records):
        raise ValueError('吞吐必须为有限正数，迭代时间必须为有限非负数')
    ordered = sorted(records, key=lambda item: item['batch'])
    selected = None
    reason = 'largest_valid_batch'
    previous = None
    for record in ordered:
        if record['iteration_ms'] > max_iteration_ms:
            reason = 'slo_violation'
            break
        if previous is not None:
            gain = (record['throughput'] - previous['throughput']) / max(previous['throughput'], 1e-12)
            if gain < min_relative_throughput_gain:
                reason = 'throughput_saturation'
                break
        selected = record
        previous = record
    if selected is None:
        raise ValueError('no batch satisfies the latency constraint')
    return {'selected_batch': selected['batch'], 'selected_record': dict(selected), 'stop_reason': reason}
```

### Analysis

#### TODO 1: Build the iteration cost ledger

- Model weights are amortized together by the tokens of this iteration, and the historical KV read volume grows with the total context length of the active requests; the compute time and the memory-access time must use the workload of the same iteration, and the iteration lower bound takes the larger of the two.
- The answer computes the memory-access time, the compute time, and the exposed overhead separately; the tests verify the units and the dominant-term judgment through compute-bound, memory-bound, and invalid-bandwidth inputs.

#### TODO 2: Compute the concurrency bounds

- Sequence slots, KV capacity, single-iteration tokens, the latency goal, and execution capability each give a bound; the effective concurrency takes the minimum of them and keeps all tied constraints.
- The answer computes the five kinds of bounds independently and then takes the minimum; the tests construct a single bottleneck, tied bottlenecks, zero remaining capacity, and invalid input, and verify the bound values and bottleneck labels.

#### TODO 3: Select the operating knee

- Check rung by rung in increasing batch order and stop at the first latency violation or adjacent throughput gain below the threshold, selecting the previous rung; do not skip the violating point to look for a feasible configuration further on.
- The answer sorts by batch and computes the adjacent gain; the tests cover latency violation, gain saturation, continued growth, a single point, and a non-monotonic curve.
## Step 5: GPU mechanism experiment — batch × context cost curve of a real model

| Learning question | CPU mechanism experiment | GPU real experiment |
| --- | --- | --- |
| How batch and context change the single-iteration cost and available capacity | Verify the cost terms, the five kinds of bounds, and the knee selection | Measure prefill, single-step decode, peak memory, and KV bytes with the same Transformers model, and confirm the capacity and latency changes under real tensor shapes |

### 5.1 Environment and fixed workload

Use the `INF-CUDA-MECHANISM` profile; the reference environment has at least 12 GB of single-GPU memory, and the first run downloads the model and needs no external dataset. For creating or restoring the environment, see the [Inference Optimization Experiments Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart); for the experiment registration, see the [Inference Optimization Experiment Asset Table](../topic_discussion/inference_optimization/experiment_assets.md). The profile preflight before running must return `status=ok`.

| Configuration layer | Fixed baseline of this experiment | Modification rule |
| --- | --- | --- |
| Model | `Qwen/Qwen3-0.6B`, same revision and dtype | Results must not be merged directly with old ones after changing the model or precision |
| Workload | batch × context matrix; synthetic token IDs | Increment the workload version after changing the matrix |
| Paired variable | Only batch and context change under the same model | Keep warmup, repeats, and the random seed consistent |
| Measurement | median / P95, KV bytes, peak memory, OOM recovery | Do not use the average to hide the long tail or a failed shape |
| Result | Status and JSON path for each shape | Use a unique `RUN_LABEL` for a formal re-measurement |


```python
RUN_MODE = 'dry_run'  # Default dry_run: only register the plan; change to real_gpu to execute the real matrix.
RUN_LABEL = 'default'  # Default default; for a formal re-measurement use a unique label, so old results are not overwritten.
PROFILE_ID = 'INF-CUDA-MECHANISM'  # Default profile; the preflight must return status=ok.
WORKLOAD_ID = 'inf-iteration-budget'  # Stable experiment identity; change it only when the protocol semantics change.
WORKLOAD_VERSION = 'v3'  # v3 is compatible with the Transformers DynamicCache and records the number of KV tensors.
GPU_MODEL_ID = 'Qwen/Qwen3-0.6B'  # Default 0.6B model; results cannot be merged directly after changing the model.
GPU_MODEL_REVISION = 'main'  # Default main; at run time it is first resolved to a local immutable commit.
GPU_DTYPE = 'bfloat16'  # Default bfloat16; change to float16 and record it separately when the hardware does not support BF16.
GPU_BATCH_SIZES = [1, 2, 4, 8]  # Default four batch rungs; increasing them raises memory and iteration time.
GPU_CONTEXT_LENGTHS = [128, 512, 1024]  # Default token length matrix; increasing it raises KV reads and capacity pressure.
GPU_WARMUP = 5  # Default warms up 5 times; used to stabilize compilation, cache, and clock state.
GPU_REPEATS = 20  # Default repeats 20 times; used to compute median and P95.
GPU_SEED = 2026  # Default random seed 2026; keeps the shape inputs re-measurable.
GPU_RESULT_DIR = 'benchmarks/results/inf_iteration_budget'  # Default repository-relative result directory.

```

### 5.2 Execute and save JSON

The execution cell measures Prefill and single-step Decode carrying `past_key_values` separately for each shape. An OOM is written into the result as failure evidence for that shape, and no production concurrency limit is inferred from it.

```python
import json
import math
import torch
import statistics
from pathlib import Path

from tools.notebook_runtime import resolve_model_commit
from tools.project_runtime import resolve_project_root


def _cache_stats(cache):
    """Support the legacy tuple and the Transformers DynamicCache, and count the KV tensor bytes."""
    tensors = []
    visited = set()

    def visit(value):
        if value is None or id(value) in visited:
            return
        if isinstance(value, torch.Tensor):
            tensors.append(value)
            return
        visited.add(id(value))
        if isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
        elif hasattr(value, 'to_legacy_cache'):
            try:
                before = len(tensors)
                visit(value.to_legacy_cache())
                if len(tensors) > before:
                    return
            except (AttributeError, NotImplementedError):
                pass
        for attr in ('key_cache', 'value_cache', 'layers', 'keys', 'values'):
            if hasattr(value, attr):
                visit(getattr(value, attr))

    visit(cache)
    return {
        'bytes': sum(t.numel() * t.element_size() for t in tensors),
        'tensor_count': len(tensors),
    }


def _cuda_latency_ms(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end))
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {'median_ms': statistics.median(samples), 'p95_ms': ordered[p95_index]}


def _cuda_recovered_after_oom():
    try:
        probe = torch.empty(1, device='cuda')
        torch.cuda.synchronize()
        del probe
        return True
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return False


def run_iteration_gpu_experiment():
    if RUN_MODE != 'real_gpu':
        return {'status': 'skipped', 'failure': "set RUN_MODE='real_gpu' after INF-CUDA-MECHANISM preflight"}
    if not torch.cuda.is_available():
        return {'status': 'failed', 'failure': 'CUDA is unavailable'}
    from transformers import AutoModelForCausalLM
    dtype = getattr(torch, GPU_DTYPE)
    torch.manual_seed(GPU_SEED)
    try:
        resolved_commit, resolution_source = resolve_model_commit(
            GPU_MODEL_ID, GPU_MODEL_REVISION, local_files_only=True
        )
        local_files_only = True
    except (FileNotFoundError, OSError):
        resolved_commit, resolution_source = resolve_model_commit(
            GPU_MODEL_ID, GPU_MODEL_REVISION, local_files_only=False
        )
        local_files_only = False
    model = AutoModelForCausalLM.from_pretrained(
        GPU_MODEL_ID, revision=resolved_commit, dtype=dtype, local_files_only=local_files_only
    ).cuda().eval()
    records = []
    for context in GPU_CONTEXT_LENGTHS:
        for batch in GPU_BATCH_SIZES:
            try:
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                input_ids = torch.randint(10, model.config.vocab_size, (batch, context), device='cuda')
                mask = torch.ones_like(input_ids)
                with torch.inference_mode():
                    prefill = _cuda_latency_ms(lambda: model(input_ids=input_ids, attention_mask=mask, use_cache=True), GPU_WARMUP, GPU_REPEATS)
                    output = model(input_ids=input_ids, attention_mask=mask, use_cache=True)
                    cache = output.past_key_values
                    decode_ids = torch.randint(10, model.config.vocab_size, (batch, 1), device='cuda')
                    decode_mask = torch.ones((batch, context + 1), dtype=mask.dtype, device='cuda')
                    decode = _cuda_latency_ms(lambda: model(input_ids=decode_ids, attention_mask=decode_mask, past_key_values=cache, use_cache=True), GPU_WARMUP, GPU_REPEATS)
                cache_stats = _cache_stats(cache)
                records.append({
                    'batch': batch, 'context_tokens': context,
                    'prefill_median_ms': prefill['median_ms'], 'prefill_p95_ms': prefill['p95_ms'],
                    'decode_median_ms': decode['median_ms'], 'decode_p95_ms': decode['p95_ms'],
                    'prefill_tokens_per_s': batch * context / (prefill['median_ms'] / 1000),
                    'decode_tokens_per_s': batch / (decode['median_ms'] / 1000),
                    'kv_cache_bytes': cache_stats['bytes'],
                    'kv_tensor_count': cache_stats['tensor_count'],
                    'peak_memory_bytes': torch.cuda.max_memory_allocated(),
                    'oom_recovered': None, 'status': 'ok',
                })
                del input_ids, mask, output, cache, decode_ids, decode_mask
            except torch.cuda.OutOfMemoryError as error:
                torch.cuda.empty_cache()
                records.append({'batch': batch, 'context_tokens': context, 'status': 'failed', 'failure': f'OOM: {error}', 'oom_recovered': _cuda_recovered_after_oom()})
    report = {'schema_version': 'inference-mechanism-gpu/v3', 'semantic_id': 'INF-ITERATION-BUDGET', 'profile_id': PROFILE_ID, 'run_label': RUN_LABEL, 'status': 'completed', 'model': {'id': GPU_MODEL_ID, 'requested_revision': GPU_MODEL_REVISION, 'resolved_commit': resolved_commit, 'resolution_source': resolution_source, 'local_files_only': local_files_only, 'dtype': GPU_DTYPE}, 'hardware': {'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda, 'torch': torch.__version__}, 'workload': {'id': WORKLOAD_ID, 'version': WORKLOAD_VERSION, 'batch_sizes': GPU_BATCH_SIZES, 'context_lengths': GPU_CONTEXT_LENGTHS, 'warmup': GPU_WARMUP, 'repeats': GPU_REPEATS, 'seed': GPU_SEED}, 'records': records, 'failure': None, 'evidence_level': 'local_mechanism_benchmark', 'decision': 'tune'}
    output_dir = resolve_project_root(Path.cwd()) / GPU_RESULT_DIR; output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / f"iteration_budget_{RUN_LABEL}.json"
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    report['result_path'] = str(result_path)
    return report


GPU_REPORT = run_iteration_gpu_experiment()
GPU_REPORT

```

### 5.3 Read the results

Read only the results saved in 5.2. First confirm the schema, environment, workload, failure, evidence level, and decision, then show median/P95, KV bytes, peak memory, and OOM recovery status by shape; do not reload the model or run measurements again.


```python
report = globals().get('GPU_REPORT', {'status': 'not_run', 'records': []})
summary = {
    'schema_version': report.get('schema_version'),
    'status': report.get('status'),
    'failure': report.get('failure'),
    'model': report.get('model'),
    'hardware': report.get('hardware'),
    'workload': report.get('workload'),
    'evidence_level': report.get('evidence_level'),
    'decision': report.get('decision', 'rerun'),
}
matrix = [
    {
        'batch': item.get('batch'), 'context_tokens': item.get('context_tokens'),
        'status': item.get('status'),
        'prefill_median_ms': item.get('prefill_median_ms'),
        'prefill_p95_ms': item.get('prefill_p95_ms'),
        'decode_median_ms': item.get('decode_median_ms'),
        'decode_p95_ms': item.get('decode_p95_ms'),
        'kv_cache_bytes': item.get('kv_cache_bytes'),
        'peak_memory_bytes': item.get('peak_memory_bytes'),
        'oom_recovered': item.get('oom_recovered'),
        'failure': item.get('failure'),
    }
    for item in report.get('records', [])
]
summary, matrix

```

### 5.4 Interpret the results and make a decision

First check whether the failed shapes recover after clearing the cache, then confirm that the model, dtype, batch × context matrix, and repeat rules are consistent. Then compare Prefill / Decode median and P95, KV bytes, and peak memory, and observe whether latency and capacity keep deteriorating once the throughput gain saturates.

`rtx5070ti_iteration_budget_v3` has formed a real-model snapshot on a single GPU. All 12 batch × context shapes completed with no OOM; `kv_cache_bytes` grows linearly with Batch and Context. This result is used to identify the capacity and throughput knee and cannot directly replace a re-measurement with a real queue and continuous batching serving.

| Observation | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and convention | `failure`, model commit, dtype, workload version | Qwen3-0.6B; commit `c1899de`; BF16; no failures | With the model and matrix fixed, the result can be used for a mechanism comparison on this machine |
| Mechanism and path | Batch, Context, KV bytes, OOM recovery | All 12 shapes succeeded; KV grows from `17.5 MiB` to `917.3 MiB`, linearly with Batch/Context | KV capacity can serve as an input to the admission bound, and is not equal to the capacity available to the service |
| Correctness | Output shape, `kv_tensor_count`, cache state | 56 KV tensors; both Prefill and single-step Decode complete | Performance must not be interpreted when the cache bytes are zero or the state is incomplete |
| Resources and performance | Prefill/Decode Median, P95, throughput, peak memory | Peak memory about `1.26–6.06 GB`; Prefill throughput tends to saturate after a medium Batch; Decode latency grows with Batch/Context | Choose candidates that meet the latency gate and do not touch the capacity bound |
| Evidence and decision | `evidence_level`, `decision` | `local_mechanism_benchmark`; `tune` | The current evidence supports capacity and latency mechanism judgments; real queues, continuous batching, and serving throughput still need a separate re-measurement |

## Related Reading

Once the single-iteration bounds are fixed, continue by observing how requests are admitted at iteration boundaries, how the batch is reorganized, and how the backend executes these choices.

- [Orca: iteration-level scheduling](https://www.usenix.org/conference/osdi22/presentation/yu)
- [vLLM: PagedAttention and high-throughput serving](https://arxiv.org/abs/2309.06180)
- [INF-CONTINUOUS-BATCHING: Continuous batching](./INF-CONTINUOUS-BATCHING_Continuous_Batching.md)
- [38: Prefill/Decode Scheduling](./38_Prefill_Decode_Scheduling.md)