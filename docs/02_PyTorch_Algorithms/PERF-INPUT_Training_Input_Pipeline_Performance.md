# PERF-INPUT. Training Input Pipeline Performance | 数据加载、装箱与输入搬运性能

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `data loader` `sample packing` `input pipeline` | **Audience:** training performance learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PERF-INPUT_Training_Input_Pipeline_Performance.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

A training batch must go through reading, preprocessing, batching, and H2D before the GPU can use it. Preparing the next batch in advance can reduce CPU waiting; overlapping copy with computation also requires additional asynchronous conditions.

Examine padding, batch-fetch waiting, and H2D time along one batch, and distinguish what prefetching and copy overlap each solve.

**Keywords:** input supply, sequential packing, padding ratio, prefetch, exposed wait

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [BASE-CPU](../guide.md#base-cpu) to run the [Step 4 problems and tests](#mechanism-practice).
- **Framework check:** also use [BASE-CPU](../guide.md#base-cpu), and after finishing Step 4 run the [framework conformance check](#framework-check).
- **GPU measurement:** read [Step 5](#gpu-experiment); the environment and fixed workload are described in its 5.1.
## Prerequisite Reading

First become familiar with Dataset, DataLoader, and the training step, then observe how a batch reaches the GPU.

- [Part 00 · 12 Data Interface and Training Lifecycle](../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.md): understand the connection between Dataset, DataLoader, and the training step.
- [Part 00 · 17 PyTorch Profiling Basics](../00_Prerequisites/17_PyTorch_Profiling_Basics.md): distinguish CPU activity, CUDA activity, and waiting.
- [Part 01 · 07 CPU/GPU Heterogeneous Scheduling](../01_Hardware_Math_and_Systems/07_CPU_GPU_Heterogeneous_Scheduling.md): understand host preparation, device execution, and data movement.
## Step 1: How input objects reach the GPU

A training batch usually goes through sample reading, decoding or tokenization, batch collation, host buffering, host-to-device movement, and finally model consumption. When each stage has independent resources, buffers are sufficient, and dependencies allow parallelism, steady-state supply is limited by the slowest stage; serial execution also adds up the time of each stage. A queue can absorb only short-term jitter and cannot eliminate a persistent supply shortfall.

| Stage | Main object | Typical resource | Observable evidence |
| --- | --- | --- | --- |
| Read and preprocess | Raw samples, token sequences | Storage, CPU, memory | Batch-fetch wait, worker busy/idle, and queue depth |
| Batch collation | Padded or packed tensors | CPU, host memory | Useful-token ratio and shape distribution |
| Host buffering and movement | Pageable or pinned-memory tensors | Memory bandwidth, PCIe | Movement time, parallel interval, and synchronization point |
| GPU consumption | Device tensors | GPU compute and memory | Kernel interval, device idle, and throughput |

![Training input pipeline and backpressure propagation](../public/02_PyTorch_Algorithms/perf_input_pipeline_map.svg)
## Step 2: How packing changes useful positions and the padding ratio

Padding extends samples of different lengths to the container length; sequential packing instead places adjacent short samples into the same fixed-capacity container without splitting samples. Let there be $J$ non-empty containers, each with capacity $C$ tokens, and let the length of the $i$-th sample be $\ell_i$. Then the useful input positions $U$, total container positions $A$, padding positions $Z$, and utilization $\eta$ are:

$$
U=\sum_i\ell_i,\qquad A=JC,\qquad Z=A-U,\qquad
\eta=\frac{U}{A}\quad(A>0).
$$

Length denotes the actual number of input tokens, not the number of supervised tokens that participate in the loss. With empty input, the utilization is defined as 1 to avoid division by zero; this convention does not mean training throughput was produced. Sequential packing preserves sample order but does not guarantee the minimum number of containers; overly long samples require separate truncation or splitting and must not secretly change the original length.

| Quantity or constraint | How to judge | Effect on real execution |
| --- | --- | --- |
| Capacity conservation | Useful positions + padding positions = container positions | When executing with fixed shapes, the share of invalid positions can be compared |
| Sample integrity and order | Each sample appears exactly once, in unchanged order | Prevents a throughput change from coming from dropped samples or reordering |
| Sample boundaries | Record the range of each sample in the container | Labels and attention boundaries must also be constructed correctly; the length plan alone cannot guarantee isolation |
| Actual computation amount | Judge together with padding, attention, and the compute-kernel implementation | Higher utilization does not mean time falls by the same ratio |
## Step 3: How prefetching and copy–compute overlap each reduce waiting

The CPU can prepare the next batch while the current batch computes, without requiring the copy to be asynchronous at the same time. Concurrent copy and compute also require an asynchronously usable host buffer, permission for non-blocking submission, independent execution resources, and a data dependency before consumption; pinned memory or a single switch alone cannot prove that overlap has occurred.

Let the preparation, copy, and compute times of batch $i$ be $p_i,h_i,c_i$, with end times $P_i,H_i,C_i$ and initial state $P_0=H_0=C_0=0$. In an ideal three-stage pipeline, each resource serves serially and overlap between resources is allowed; the start times $S_i^p,S_i^h,S_i^c$ and exposed wait $W_i$ satisfy:

$$
S_i^p=P_{i-1},\quad P_i=S_i^p+p_i,\qquad
S_i^h=\max(P_i,H_{i-1}),\quad H_i=S_i^h+h_i,
$$
$$
S_i^c=\max(H_i,C_{i-1}),\quad C_i=S_i^c+c_i,\qquad
W_i=\max(0,S_i^c-C_{i-1}).
$$

Without prefetching, preparation must also wait for the previous batch's computation to end; when the copy is not allowed to overlap with computation, the copy must also wait for the previous batch's computation to end. The first-batch wait includes pipeline fill, and only later gaps reflect a persistent supply shortfall. This deterministic model assumes sufficient buffers and durations that do not change with contention; real finite queues and resource competition require measurement.

| Condition | Stage it controls | How scheduling proceeds without it |
| --- | --- | --- |
| Prepare the next batch early | CPU preparation and the previous batch's GPU computation | Preparation waits for the previous batch's computation to end |
| Asynchronous host buffer and non-blocking submission | Host submission and device copy | The current conservative model serializes copy and computation |
| Independent copy resource | Concurrent copy and computation | The copy waits for the previous batch's computation to end, while the CPU can still prefetch |
| Consumption dependency | Compute only after this batch's copy completes | Must be preserved on every path; data that is not ready must not be read for the sake of overlap |

![Serial input path and pipeline overlap path](../public/02_PyTorch_Algorithms/perf_input_overlap_timeline.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement sequential packing, capacity conservation, and staged scheduling

Given the input sample lengths and three-stage times, first generate a sequential packing plan that does not split samples, then compute capacity utilization, and finally control CPU prefetching and copy–compute overlap separately. The skeleton handles input validity and timeline output; the problems complete state accumulation, capacity accounting, and the start times of the three stages.

| TODO / function | Mechanism the learner implements | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Update the packing state<br>`build_greedy_packs` | Record samples and accumulate lengths | No splitting, no dropped samples, order preserved; capacity is a positive integer | Tail pack, exactly full, overlong, and invalid lengths |
| TODO 2: Account for input positions<br>`packing_accounting` | Compute useful, container, and padding positions plus utilization | Capacity conservation; non-empty containers are valid; empty input handled by convention | Non-zero padding, empty input, invalid containers |
| TODO 3: Advance the stage times by recurrence<br>`schedule_input_pipeline` | Control the wait dependencies of preparation and copy separately | CPU prefetching does not depend on the copy switch; computation waits for this batch's copy and the previous batch's computation | Fully serial, prefetch only, full overlap, supply shortfall, and non-finite durations |

```python
import math

```


```python
def build_greedy_packs(lengths: list[int], capacity: int) -> list[list[int]]:
    """Generate a pack length plan in input order without splitting samples."""
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
        raise ValueError("capacity 必须为正数")
    if any((not isinstance(length, int)) or isinstance(length, bool) or length <= 0 for length in lengths):
        raise ValueError("样本长度必须为正整数")
    if any(length > capacity for length in lengths):
        raise ValueError("存在超过 pack 容量的样本")
    packs, current, current_tokens = [], [], 0
    for length in lengths:
        if current and current_tokens + length > capacity:
            packs.append(current)
            current, current_tokens = [], 0
        # TODO 1: Update the pack state.
        # current = ???
        # current_tokens = ???
        raise NotImplementedError("TODO 1：请更新装箱状态")
    if current:
        packs.append(current)
    return packs


def packing_accounting(packs: list[list[int]], capacity: int) -> dict[str, float]:
    """Compute the token conservation ledger of packing."""
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
        raise ValueError("容量必须为正整数")
    if any(not pack or any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in pack)
           or sum(pack) > capacity for pack in packs):
        raise ValueError("容量非法或 pack 超过容量")
    # TODO 2: Build the token conservation ledger.
    # useful_tokens = ???
    # container_tokens = ???
    # padding_tokens = ???
    # efficiency = ???
    raise NotImplementedError("TODO 2：请统计输入位置")
    return dict(useful_tokens=useful_tokens, container_tokens=container_tokens,
                padding_tokens=padding_tokens, efficiency=efficiency)


def schedule_input_pipeline(
    prepare_times_ms: list[float], h2d_times_ms: list[float], compute_times_ms: list[float], *,
    prefetch: bool, pinned: bool, non_blocking: bool, separate_copy_stream: bool,
) -> list[dict[str, float]]:
    """Advance the prepare, H2D, and compute timeline of consecutive batches by recurrence."""
    if not prepare_times_ms or not (len(prepare_times_ms) == len(h2d_times_ms) == len(compute_times_ms)):
        raise ValueError("三个阶段必须提供等长的非空时间序列")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
           for values in (prepare_times_ms, h2d_times_ms, compute_times_ms) for value in values):
        raise ValueError("阶段时间必须有限且非负")
    if any(type(flag) is not bool for flag in (prefetch, pinned, non_blocking, separate_copy_stream)):
        raise ValueError("调度开关必须为布尔值")
    copy_overlap = pinned and non_blocking and separate_copy_stream
    prepare_end = copy_end = compute_end = 0.0
    timeline = []
    for prepare_ms, h2d_ms, compute_ms in zip(prepare_times_ms, h2d_times_ms, compute_times_ms):
        previous_compute_end = compute_end
        # TODO 3: Advance the input pipeline.
        # prepare_start = ???
        # copy_start = ???
        # compute_start = ???
        raise NotImplementedError("TODO 3：请递推阶段时间")
        prepare_end = prepare_start + prepare_ms
        copy_end = copy_start + h2d_ms
        compute_end = compute_start + compute_ms
        timeline.append({
            "prepare_start_ms": prepare_start, "prepare_end_ms": prepare_end,
            "h2d_start_ms": copy_start, "h2d_end_ms": copy_end,
            "compute_start_ms": compute_start, "compute_end_ms": compute_end,
            "exposed_wait_ms": max(0.0, compute_start - previous_compute_end),
        })
    return timeline
```

## Tests

Check packing order, capacity conservation, and the three-stage dependencies, changing the prefetch and copy switches separately.

```python
def test_greedy_packs_and_invalid_lengths():
    """Packing results must preserve order, keep the tail pack, and reject invalid sample lengths."""
    lengths = [6, 3, 7, 2, 1]
    packs = build_greedy_packs(lengths, 10)
    assert packs == [[6, 3], [7, 2, 1]]
    assert [item for pack in packs for item in pack] == lengths
    for invalid in ([0, 3], [11]):
        try:
            build_greedy_packs(invalid, 10)
        except ValueError:
            pass
        else:
            raise AssertionError("非法样本长度必须报错")


def test_accounting_and_padding():
    """Useful, padding, and container Tokens must be conserved, and non-zero padding must be covered."""
    record = packing_accounting([[6, 3], [7]], 10)
    assert record == {"useful_tokens": 16, "container_tokens": 20,
                      "padding_tokens": 4, "efficiency": 0.8}
    assert record["useful_tokens"] + record["padding_tokens"] == record["container_tokens"]
    assert packing_accounting([], 10)["efficiency"] == 1.0


def test_serial_and_overlapped_pipeline():
    """The serial path keeps input waiting, and full asynchronous conditions can hide the second batch's input."""
    serial = schedule_input_pipeline([4, 4], [2, 2], [10, 10],
        prefetch=False, pinned=True, non_blocking=True, separate_copy_stream=True)
    overlap = schedule_input_pipeline([4, 4], [2, 2], [10, 10],
        prefetch=True, pinned=True, non_blocking=True, separate_copy_stream=True)
    assert [item["compute_start_ms"] for item in serial] == [6.0, 22.0]
    assert [item["exposed_wait_ms"] for item in serial] == [6.0, 6.0]
    assert [item["compute_start_ms"] for item in overlap] == [6.0, 16.0]
    assert overlap[1]["exposed_wait_ms"] == 0.0


def test_input_starvation_and_missing_stream():
    """Preparation that is too slow still exposes waiting, and overlap must not be claimed when the independent copy stream is missing."""
    starved = schedule_input_pipeline([12, 12], [5, 5], [10, 10],
        prefetch=True, pinned=True, non_blocking=True, separate_copy_stream=True)
    serialized = schedule_input_pipeline([4, 4], [2, 2], [10, 10],
        prefetch=True, pinned=True, non_blocking=True, separate_copy_stream=False)
    assert starved[1]["exposed_wait_ms"] == 2.0
    assert serialized[1]["exposed_wait_ms"] == 2.0
    try:
        schedule_input_pipeline([1], [1, 2], [1], prefetch=True, pinned=True,
                                non_blocking=True, separate_copy_stream=True)
    except ValueError:
        pass
    else:
        raise AssertionError("阶段时间序列长度不一致时必须报错")


def test_prefetch_independent_of_copy_options():
    flags = dict(prefetch=True, pinned=True, non_blocking=True, separate_copy_stream=True)
    for key in ("pinned", "non_blocking", "separate_copy_stream"):
        timeline = schedule_input_pipeline([4, 4], [2, 2], [10, 10], **{**flags, key: False})
        assert timeline[1]["prepare_start_ms"] == 4
        assert timeline[1]["h2d_start_ms"] == 16
        assert timeline[1]["exposed_wait_ms"] == 2


def test_strict_lengths_and_packs():
    for bad in (0, -1, True, 1.5):
        try:
            build_greedy_packs([1], bad)
        except ValueError:
            pass
        else:
            raise AssertionError("非法容量未被拒绝")
    for packs in ([[True]], [[-1]], [[]], [[11]]):
        try:
            packing_accounting(packs, 10)
        except ValueError:
            pass
        else:
            raise AssertionError("非法容器未被拒绝")
    assert build_greedy_packs([], 10) == []
    assert build_greedy_packs([10, 10], 10) == [[10], [10]]


def test_nonfinite_stage_times():
    flags = dict(prefetch=True, pinned=True, non_blocking=True, separate_copy_stream=True)
    for bad in (float("nan"), float("inf"), -1, True):
        for index in range(3):
            stages = [[1], [1], [1]]
            stages[index] = [bad]
            try:
                schedule_input_pipeline(*stages, **flags)
            except ValueError:
                pass
            else:
                raise AssertionError("非法耗时未被拒绝")


def test_zero_times_and_dependencies():
    timeline = schedule_input_pipeline([0, 0], [0, 0], [0, 0], prefetch=True,
        pinned=True, non_blocking=True, separate_copy_stream=True)
    assert all(all(value == 0 for value in point.values()) for point in timeline)
    assert timeline[-1]["compute_end_ms"] == 0


test_greedy_packs_and_invalid_lengths()
test_accounting_and_padding()
test_serial_and_overlapped_pipeline()
test_input_starvation_and_missing_stream()
test_prefetch_independent_of_copy_options()
test_strict_lengths_and_packs()
test_nonfinite_stage_times()
test_zero_times_and_dependencies()
print("✅ 装箱守恒、独立预取与阶段依赖测试通过")
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code and pass the tests yourself first.<br>
> If you get stuck and have no idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
def build_greedy_packs(lengths: list[int], capacity: int) -> list[list[int]]:
    """Generate a pack length plan in input order without splitting samples."""
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
        raise ValueError("capacity 必须为正数")
    if any((not isinstance(length, int)) or isinstance(length, bool) or length <= 0 for length in lengths):
        raise ValueError("样本长度必须为正整数")
    if any(length > capacity for length in lengths):
        raise ValueError("存在超过 pack 容量的样本")
    packs, current, current_tokens = [], [], 0
    for length in lengths:
        if current and current_tokens + length > capacity:
            packs.append(current)
            current, current_tokens = [], 0
        # TODO 1: Update the pack state.
        current.append(length)
        current_tokens += length
    if current:
        packs.append(current)
    return packs


def packing_accounting(packs: list[list[int]], capacity: int) -> dict[str, float]:
    """Compute the token conservation ledger of packing."""
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
        raise ValueError("容量必须为正整数")
    if any(not pack or any(not isinstance(x, int) or isinstance(x, bool) or x <= 0 for x in pack)
           or sum(pack) > capacity for pack in packs):
        raise ValueError("容量非法或 pack 超过容量")
    # TODO 2: Build the token conservation ledger.
    useful_tokens = sum(sum(pack) for pack in packs)
    container_tokens = len(packs) * capacity
    padding_tokens = container_tokens - useful_tokens
    efficiency = useful_tokens / container_tokens if container_tokens else 1.0
    return dict(useful_tokens=useful_tokens, container_tokens=container_tokens,
                padding_tokens=padding_tokens, efficiency=efficiency)


def schedule_input_pipeline(
    prepare_times_ms: list[float], h2d_times_ms: list[float], compute_times_ms: list[float], *,
    prefetch: bool, pinned: bool, non_blocking: bool, separate_copy_stream: bool,
) -> list[dict[str, float]]:
    """Advance the prepare, H2D, and compute timeline of consecutive batches by recurrence."""
    if not prepare_times_ms or not (len(prepare_times_ms) == len(h2d_times_ms) == len(compute_times_ms)):
        raise ValueError("三个阶段必须提供等长的非空时间序列")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0
           for values in (prepare_times_ms, h2d_times_ms, compute_times_ms) for value in values):
        raise ValueError("阶段时间必须有限且非负")
    if any(type(flag) is not bool for flag in (prefetch, pinned, non_blocking, separate_copy_stream)):
        raise ValueError("调度开关必须为布尔值")
    copy_overlap = pinned and non_blocking and separate_copy_stream
    prepare_end = copy_end = compute_end = 0.0
    timeline = []
    for prepare_ms, h2d_ms, compute_ms in zip(prepare_times_ms, h2d_times_ms, compute_times_ms):
        previous_compute_end = compute_end
        # TODO 3: Advance the input pipeline.
        prepare_start = prepare_end if prefetch else max(prepare_end, compute_end)
        copy_start = max(prepare_start + prepare_ms, copy_end) if copy_overlap else max(prepare_start + prepare_ms, copy_end, compute_end)
        compute_start = max(copy_start + h2d_ms, compute_end)
        prepare_end = prepare_start + prepare_ms
        copy_end = copy_start + h2d_ms
        compute_end = compute_start + compute_ms
        timeline.append({
            "prepare_start_ms": prepare_start, "prepare_end_ms": prepare_end,
            "h2d_start_ms": copy_start, "h2d_end_ms": copy_end,
            "compute_start_ms": compute_start, "compute_end_ms": compute_end,
            "exposed_wait_ms": max(0.0, compute_start - previous_compute_end),
        })
    return timeline
```

### Analysis

#### TODO 1: Update the packing state

- When the current container cannot fit a new sample, first save the loaded samples and then continue from a new container; preserving order does not mean optimal packing.
- The answer updates the list and the accumulated length together; the tests check the tail pack, complete coverage, exactly full, and invalid lengths.

#### TODO 2: Account for input positions

- Useful positions come from the original sample lengths, container positions come from the container count times capacity, and padding is the difference between the two.
- The answer computes the three counts and the utilization; the non-zero padding test verifies conservation, empty input uses the conventional value, and the invalid-container test prevents negative numbers or empty packs from manufacturing a fake efficiency.

#### TODO 3: Advance the stage times by recurrence

- Prefetching determines whether preparation waits for the previous batch's computation; the asynchronous copy condition determines whether the copy waits for the previous batch's computation; the two are judged separately.
- The answer always preserves the order of each resource and the consumption dependency; the prefetch-only case requires the CPU to prepare ahead while the copy remains serial, and the full-overlap and supply-shortfall cases verify whether waiting is really hidden.
<a id="framework-check"></a>

## Framework conformance check (optional)

Use PyTorch's `TensorDataset` and `DataLoader` to hand the Step 4 packing plan to the real batch sampling interface, and check whether the same sample indices and lengths reach the consumer completely and in order; also use fixed batching to check tail-batch behavior. The check runs only on a single CPU process; it does not re-prove the packing algorithm and does not verify pinned memory, prefetch speed, or copy overlap.

| Check target | Step 4 teaching implementation | Mature framework CPU path | Shared input and pass condition |
| --- | --- | --- | --- |
| Downstream preservation of the packing plan | `build_greedy_packs` preserves sample order and outputs a length plan | `TensorDataset`, `DataLoader(batch_sampler=...)` | Lengths [4,1,1,3,2], capacity 6; the actual batch lengths are [[4,1,1],[3,2]], indices complete and non-duplicated |
| Total useful input positions | `packing_accounting` accumulates the actual sample lengths | Sum of the length tensor output by DataLoader | The same five samples, total 11 in both; the input token count is not equated with the supervised token count |
| Keep and drop the tail batch | Sequential packing of unit-length samples keeps the tail pack | `DataLoader(batch_size=2, drop_last=False/True)` | Five samples; when kept, batches are [2,2,1]; when dropped, only indices [0,1,2,3] remain |

```python
from importlib.metadata import version

try:
    import torch
    from torch.utils.data import DataLoader, TensorDataset
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    framework_check = {
        "status": "skipped",
        "reason": "缺少 PyTorch；按 docs/guide.md#base-cpu 准备 BASE-CPU 后运行本单元。",
    }
else:
    def check_input_data_interface():
        """Check the sample order, coverage, and tail-batch behavior after the packing plan is handed to DataLoader."""
        lengths = [4, 1, 1, 3, 2]
        capacity = 6
        packs = build_greedy_packs(lengths, capacity)
        # The plan gives lengths in original sample order; convert them to the corresponding contiguous sample indices for DataLoader.
        cursor, batch_indices = 0, []
        for pack in packs:
            batch_indices.append(list(range(cursor, cursor + len(pack))))
            cursor += len(pack)
        dataset = TensorDataset(torch.arange(len(lengths), device="cpu"),
                                torch.tensor(lengths, device="cpu"))
        loader = DataLoader(dataset, batch_sampler=batch_indices, num_workers=0)
        observed = [(ids.tolist(), sizes.tolist()) for ids, sizes in loader]
        observed_ids = [sample_id for ids, _ in observed for sample_id in ids]
        observed_lengths = [sizes for _, sizes in observed]
        accounting = packing_accounting(packs, capacity)

        # Standard fixed-length batching uses another five samples to independently check the framework's keep-tail and drop-tail behavior.
        keep = DataLoader(dataset, batch_size=2, shuffle=False, drop_last=False, num_workers=0)
        drop = DataLoader(dataset, batch_size=2, shuffle=False, drop_last=True, num_workers=0)
        kept_ids = [ids.tolist() for ids, _ in keep]
        dropped_ids = [ids.tolist() for ids, _ in drop]
        unit_packs = build_greedy_packs([1] * len(lengths), 2)
        checks = {
            "sample_order_and_coverage_preserved": observed_ids == list(range(len(lengths))),
            "planned_lengths_preserved": observed_lengths == packs == [[4, 1, 1], [3, 2]],
            "useful_token_count_preserved": sum(sum(sizes) for _, sizes in observed)
                                           == accounting["useful_tokens"] == 11,
            "tail_kept_matches_unit_length_plan": [len(ids) for ids in kept_ids]
                                                  == [len(pack) for pack in unit_packs] == [2, 2, 1],
            "tail_dropped_without_reordering": dropped_ids == [[0, 1], [2, 3]],
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise AssertionError(f"框架一致性核对失败：{failed}")
        return {
            "status": "passed", "check_kind": "data_interface",
            "versions": {"torch": version("torch")}, "checks": checks,
            "observed_batches": observed, "kept_batches": kept_ids, "dropped_batches": dropped_ids,
        }

    framework_check = check_input_data_interface()

framework_check
```

<a id="gpu-experiment"></a>

## Step 5: GPU mechanism experiment — comparing input supply configurations

The CPU problems verify packing conservation and the dependencies between preparation and copy; the GPU experiment fixes the already-generated host tensors and the forward matrix computation, and compares pageable memory, pinned memory, and multi-process prefetch configurations. There is currently no packing, backward pass, or independent copy stream, so this cannot prove packing benefit, full training speedup, or copy–compute overlap.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether a configuration change reduces supply waiting and improves completion time | Sequential packing and padding ratio, DataLoader sample and tail-batch preservation, ideal stage scheduling | Batch-fetch wait, default-stream H2D, synchronized step time and throughput; local evidence for a real training input candidate |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses `PERF-CUDA-MECHANISM`. On the first run, create and pre-check the environment according to the [topic Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart); see the [experiment asset table](../topic_discussion/performance_optimization/experiment_assets.md) for the input and result registration.

| Configuration layer | Fixed setting in this section | Modification rule |
| --- | --- | --- |
| Data and computation | Fixed seed 42, local synthetic host tensors; batch 8, sequence 128, features 512, matrix forward computation | No external download, disk read, or tokenization; the full data stays resident in host memory |
| Comparison matrix | Pageable memory single process; pinned + non-blocking single process; 2 workers + pinned + non-blocking + prefetch | The first and third items differ in several configurations; use the middle item to help separate them, and do not attribute the whole difference to a single switch |
| Measurement | 10 warmup steps, 80 formal steps; per-step synchronization; batch-fetch wall clock, H2D event time, and full-step wall clock | The default stream does not construct copy–compute concurrency; the step includes the checksum transfer back, and iterator creation is not counted in the step |
| Statistics | Median, P95, total samples / total step time, and allocation peak | Only summaries are currently stored, without per-step samples; the tail and measurement fluctuation cannot be reconstructed |
| Numerical check | Compare the cumulative mean checksum of the baseline and prefetch configurations | No element-wise comparison, and the intermediate configuration is not included in the final automatic decision |
| Result asset | `benchmarks/results/perf_input_pipeline/perf-input_<run_label>.json` | Unique label to prevent overwriting; 5.3 can read it independently |

```python
RUN_MODE = "dry_run"  # Default dry_run; change to real_gpu to execute the real matrix.
RUN_LABEL = "default"  # Default default; change to a unique label for a formal re-measurement.
PROFILE_ID = "PERF-CUDA-MECHANISM"  # Default performance mechanism environment.
SEMANTIC_ID = "PERF-INPUT"  # Stable mechanism ID.
GPU_CONFIG = {
    "batch_size": 8,        # Default 8; the three paths keep the same value.
    "seq_len": 128,         # Default 128; represents the Token dimension.
    "feature_dim": 512,     # Default 512; controls movement volume and matrix computation amount.
    "warmup_steps": 10,     # Default 10; not counted in statistics.
    "repeat_steps": 80,     # Default 80; statistics for median and P95.
    "candidate_workers": 2, # Default 2; number of worker processes for the multi-worker candidate.
    "prefetch_factor": 2,   # Default 2; number of batches prefetched per worker.
    "seed": 42,             # Default 42; fixes samples and weights.
}
RESULTS_RELATIVE_DIR = "benchmarks/results/perf_input_pipeline"

```

### 5.2 Execute and save JSON

Pre-check the environment first, then run the three DataLoader configurations; `dry_run` does not import a CUDA framework. The data is already in memory, so the results reflect the combination of batch fetch, pinned memory, and forward consumption, and do not include real storage or tokenization cost.

```python
from pathlib import Path
import json
import platform
import statistics
import subprocess
import sys
import time

if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("RUN_MODE 只能为 dry_run 或 real_gpu")
for key in ("batch_size", "seq_len", "feature_dim", "warmup_steps", "repeat_steps",
            "candidate_workers", "prefetch_factor"):
    value = GPU_CONFIG[key]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{key} 必须为正整数")

if RUN_MODE == "real_gpu":
    import torch
    from torch.utils.data import DataLoader, Dataset
    from tools.project_runtime import resolve_project_root, save_json_record_once

    if not RUN_LABEL or RUN_LABEL == "default" or Path(RUN_LABEL).name != RUN_LABEL:
        raise ValueError("正式运行需要不含目录分隔符的唯一 RUN_LABEL")
    REPO_ROOT = resolve_project_root()
    RESULTS_DIR = REPO_ROOT / RESULTS_RELATIVE_DIR
    result_path = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    if result_path.exists():
        raise FileExistsError("同标签结果已存在：读取已有结果，或更换 RUN_LABEL")
    subprocess.run([sys.executable, str(REPO_ROOT / "tools/environment_preflight.py"),
                    "--profile", PROFILE_ID], check=True)

    class FixedTensorDataset(Dataset):
        """Use reproducible CPU tensors to simulate samples that have already been decoded or tokenized."""
        def __init__(self, count, seq_len, feature_dim, seed):
            generator = torch.Generator().manual_seed(seed)
            self.samples = torch.randn(count, seq_len, feature_dim, generator=generator)
        def __len__(self):
            return self.samples.shape[0]
        def __getitem__(self, index):
            return self.samples[index]
    
    def _p95(values):
        ordered = sorted(values)
        return ordered[int(0.95 * (len(ordered) - 1))]
    
    def _run_path(dataset, weight, spec):
        kwargs = dict(batch_size=GPU_CONFIG["batch_size"], shuffle=False,
                      num_workers=spec["workers"], pin_memory=spec["pin_memory"], drop_last=True)
        if spec["workers"] > 0:
            kwargs.update(prefetch_factor=GPU_CONFIG["prefetch_factor"], persistent_workers=True)
        iterator = iter(DataLoader(dataset, **kwargs))
        waits, copies, steps, checksum = [], [], [], 0.0
        total = GPU_CONFIG["warmup_steps"] + GPU_CONFIG["repeat_steps"]
        torch.cuda.reset_peak_memory_stats()
        for step in range(total):
            wall_start = time.perf_counter()
            batch = next(iterator)
            after_next = time.perf_counter()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            device_batch = batch.to("cuda", non_blocking=spec["non_blocking"])
            end.record()
            checksum += float(torch.matmul(device_batch, weight).mean().detach().cpu())
            torch.cuda.synchronize()
            if step >= GPU_CONFIG["warmup_steps"]:
                waits.append((after_next - wall_start) * 1000)
                copies.append(begin.elapsed_time(end))
                steps.append((time.perf_counter() - wall_start) * 1000)
        elapsed = sum(steps) / 1000
        return {
            **spec, "batch_wait_median_ms": statistics.median(waits),
            "h2d_median_ms": statistics.median(copies),
            "step_median_ms": statistics.median(steps), "step_p95_ms": _p95(steps),
            "samples_per_second": GPU_CONFIG["repeat_steps"] * GPU_CONFIG["batch_size"] / elapsed,
            "peak_allocated_mb": torch.cuda.max_memory_allocated() / 2**20, "checksum": checksum,
        }
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU；无 GPU 时保持 RUN_MODE="dry_run"。')
    torch.manual_seed(GPU_CONFIG["seed"])
    count = (GPU_CONFIG["warmup_steps"] + GPU_CONFIG["repeat_steps"]) * GPU_CONFIG["batch_size"]
    dataset = FixedTensorDataset(count, GPU_CONFIG["seq_len"], GPU_CONFIG["feature_dim"], GPU_CONFIG["seed"])
    weight = torch.randn(GPU_CONFIG["feature_dim"], GPU_CONFIG["feature_dim"], device="cuda")
    matrix = {
        "pageable_single": {"workers": 0, "pin_memory": False, "non_blocking": False},
        "pinned_single": {"workers": 0, "pin_memory": True, "non_blocking": True},
        "prefetched_pinned": {"workers": GPU_CONFIG["candidate_workers"], "pin_memory": True, "non_blocking": True},
    }
    metrics = {name: _run_path(dataset, weight, spec) for name, spec in matrix.items()}
    base, candidate = metrics["pageable_single"], metrics["prefetched_pinned"]
    diff = abs(candidate["checksum"] - base["checksum"]) / max(abs(base["checksum"]), 1e-12)
    passed = diff <= 1e-5
    record = {
        "schema_version": "performance-mechanism-gpu/v1", "profile_id": PROFILE_ID,
        "semantic_id": SEMANTIC_ID, "run_label": RUN_LABEL,
        "framework": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda},
        "hardware": {"device": torch.cuda.get_device_name(0),
                     "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "workload": GPU_CONFIG, "metrics": metrics,
        "correctness": {"checksum_relative_diff": diff, "passed": passed},
        "failure": None, "evidence_level": "local_mechanism_benchmark",
        "decision": "accept_prefetch_for_throughput_and_tail_latency" if passed and
                    candidate["samples_per_second"] > base["samples_per_second"] and
                    candidate["step_p95_ms"] < base["step_p95_ms"] else "tune_input_pipeline",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json_record_once(result_path, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))
else:
    print({"run_mode": RUN_MODE, "profile_id": PROFILE_ID, "semantic_id": SEMANTIC_ID, "config": GPU_CONFIG})
```

### 5.3 Read the results

Read independently using an existing `RUN_LABEL`; there is no need to execute 5.2 or switch to `real_gpu`. First check the conditions, failure, and checksum, then compare the waiting, median, tail latency, and throughput of the three configurations.

```python
from pathlib import Path
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULTS_RELATIVE_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
if not result_path.is_file():
    if RUN_MODE == "real_gpu":
        raise FileNotFoundError(f"未找到结果：{result_path}")
    record = {"status": "not_run", "result_path": str(result_path)}
    print(record)
else:
    record = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps({key: record.get(key) for key in (
        "schema_version", "run_label", "framework", "hardware", "workload",
        "correctness", "failure", "evidence_level", "decision",
    )}, ensure_ascii=False, indent=2))
    print("配置 | 取批中位 ms | H2D 中位 ms | 步骤中位 ms | P95 ms | 样本/s | 分配峰值 MiB")
    for name, metrics in record["metrics"].items():
        print(name, metrics["batch_wait_median_ms"], metrics["h2d_median_ms"],
              metrics["step_median_ms"], metrics["step_p95_ms"],
              metrics["samples_per_second"], metrics["peak_allocated_mb"])
```

### 5.4 Interpret the results and make a decision

The current registration is [rtx5070ti_input_v1](../../benchmarks/results/perf_input_pipeline/perf-input_rtx5070ti_input_v1.json). The three configurations have the same cumulative checksum; the pinned single process has the lowest step median, and multi-process prefetch has better waiting, P95, and throughput. The original decision was `accept_prefetch_candidate`, which applies to this supply configuration and is not optimal on every metric.

This result contains only summaries and one configuration order, so per-step fluctuation cannot be recomputed and a stable benefit cannot be proven. The same checksum also does not mean element-wise agreement; before adoption in real training, numerical comparison and repeated measurement must be added.

| Observation item | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Execution and checksum | `failure`, `checksum`, and `correctness` | No failure; the three cumulative values are equal; relative difference between baseline and prefetch is 0 | Supports this cumulative-value check, not extended to full training quality |
| Batch-fetch wait | `batch_wait_median_ms` | Pageable 0.141, pinned 0.139, prefetch 0.038 ms | Prefetch is about 73.1% lower than pageable memory, and must still be combined with total time |
| Movement and step median | `h2d_median_ms`, `step_median_ms` | Pinned is about 0.152 and 0.379 ms respectively, the lowest of the three | If typical step latency matters, re-measure the pinned single process first |
| Tail latency and throughput | `step_p95_ms`, `samples_per_second` | Prefetch is about 0.488 ms and 20,303 samples/s, the best of the three | If sustained throughput and the tail matter, re-measure the prefetch configuration |
| Overlap scope | Timing method and stream configuration | Default-stream H2D, synchronized every step | No copy–compute concurrency timeline is provided, so do not claim H2D has been hidden |
## Related Reading

Consult the asynchronous and pinned-memory behavior of DataLoader and CUDA, then compare them with the input pipeline measurement.

- [PyTorch DataLoader official documentation](https://pytorch.org/docs/stable/data.html#torch.utils.data.DataLoader)
- [PyTorch CUDA semantics: asynchronous execution and pinned memory](https://pytorch.org/docs/stable/notes/cuda.html)
- [Performance Optimization · 05 Computation, Communication, and I/O](../topic_discussion/performance_optimization/05_compute_communication_and_io.md): analyze the waiting among input preparation, H2D, and computation.
- [PERF-IO: Artifact, State Transfer, and Output I/O Critical Path](./PERF-IO_Artifact_State_and_Output_IO_Critical_Path.md)
