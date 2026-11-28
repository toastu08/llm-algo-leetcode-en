# 17. Heterogeneous Training CPU Offload NVMe Offload | 异构训练：CPU 与 NVMe 卸载

**Difficulty:** Advanced | **Environment:** [CPU-first, GPU optional](#runtime-environment) | **Tags:** `CPU Offload`, `NVMe Offload`, `state transfer` | **Audience:** learners who understand training state and the memory hierarchy

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/17_Heterogeneous_Training_CPU_Offload_NVMe_Offload.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

After moving states off the GPU, the model may fit, but the data the computation needs must still arrive in time. Which states stay on the CPU for updates, which parameters must be brought into the GPU, and which activations must be fetched back by the time of the backward pass? Each kind of object has its own transfer direction and time of use.

NVMe is a storage access protocol; in this page, NVMe offload means placing states on persistent storage that uses this protocol, then bringing them into the host or GPU as the computation requires. Starting from the objects being moved and their directions, this section uses data volume, effective bandwidth, and the available compute window to estimate the wait.

<a id="runtime-environment"></a>

## Runtime Environment

- **Base exercise:** Use the [base CPU environment](../guide.md#base-cpu) and run the [problems and tests](#mechanism-practice). The Python standard library estimates from the given bandwidth, fixed overhead, and compute window; it does not access storage or devices.
- **GPU comparison:** Use the [performance mechanism environment](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart) or a compatible existing CUDA PyTorch environment and go to [Step 5](#gpu-offload-experiment). Only CUDA PyTorch and an NVIDIA GPU are required; nvcc and DeepSpeed are not. By default, read reads a registered JSON record, plan only shows the plan, and measure performs an explicit measurement.

## Prerequisite Reading

First look at [16. DeepSpeed ZeRO Config](./16_DeepSpeed_Zero_Config.md) to understand state sharding and offload configuration, then use this page to judge whether the state transfer corresponding to a configuration may enter the critical path.
## Step 1: First determine who needs which data

Each kind of state determines its transfer method by its consumers: parameters are ready before the corresponding layer's computation; CPU optimizer offload keeps state on the host to complete the update, and exchanges gradients or updated parameters according to the implementation; activations are saved in the forward pass and fetched back before they are used in the backward pass.

Taking a parameter shard on NVMe as an example, bringing it in may go through two legs, "storage → host staging → GPU"; write-back and other state traffic are counted separately. The table below distinguishes each kind of object, and the figure expands this parameter transfer from storage through the host to the GPU.

| Object | Data path that must be tracked | Additional cost to account for |
| --- | --- | --- |
| Optimizer state | CPU residency and update; exchanges gradients or updated parameters according to the implementation | CPU computation, host memory, and the actual exchanged volume |
| Parameter shard | Transferred into the GPU from the CPU or from NVMe via host staging | Transfer in, write-back, prefetch, and workspace |
| Activation | Saved to the host in the forward pass, fetched back before use in the backward pass | Both directions of save and fetch-back, lifetime, and buffer |

![The two-leg path of a parameter transfer](../public/04_CUDA_and_System_Optimization/offload_parameter_transfer_path.svg)

## Step 2: How does a single-leg transfer convert to milliseconds

Let the one-way transfer volume be $S$, the effective bandwidth of that path be $B$, and the fixed overhead per request be $T_s$. Measured in decimal MB, GB/s, and milliseconds, $1\,\text{GB/s}=1\,\text{MB/ms}$; for example, 1000 MB, 10 GB/s, and a fixed overhead of 1 ms correspond to 100 ms of data transfer plus 1 ms of preparation, 101 ms in total. MB and GB use decimal units; if data is given in MiB or GiB, convert it first. The fixed overhead is counted per request already issued, so a zero-byte request still counts preparation, while a request not issued counts zero.

$$
T_{payload,ms}=\frac{S_{MB}}{B_{GB/s}},\qquad
T_{transfer,ms}=T_{s,ms}+T_{payload,ms}
$$

When one copy of parameters is transferred serially via NVMe → host → GPU, the second leg must wait for the first leg to finish completely. Continuing with the constructed values: the first leg is 2 GB/s and the second is 10 GB/s, each has 1 ms of fixed overhead, and when both are 1000 MB they need 501 ms and 101 ms respectively, reaching the GPU at 602 ms at the earliest. If the second leg only becomes available at 600 ms, the transfer must wait until 701 ms; with the same effective bandwidth, data readiness is still delayed. Here the entire copy is transferred serially; with block-wise pipelining, the readiness and buffer reuse of each block should be tracked further. The effective bandwidth and the path availability time must also be taken at the current access granularity and concurrency state.

## Step 3: How does the data-ready time determine consumer waiting

The consumer needs the data when the independent compute window $W$ ends. Each leg can start only after the data arrives and its own path is available; let $F_{i-1}$ be the end time of the previous leg, $A_i$ the earliest available time of the current path, and $D_i$ the transfer duration of this leg; then $F_0=0$, and the end time $F_n$ of the last leg determines how much longer the consumer must wait. All times are measured from the start of this computation, and the entire compute window is used only once.

$$
F_i=\max(F_{i-1},A_i)+D_i,\qquad
T_{exposed,ms}=\max(0,F_n-W)
$$

With a single leg that can start at 0 ms and takes 101 ms, a 20 ms compute window leaves 81 ms of waiting, while a 120 ms window leaves zero; with two serial legs available at 0 ms and totaling 602 ms, the consumer waits 582 ms: the 20 ms is one window measured from the start of this computation, deducted only once from the final ready time. The figure below expands the two windows of a single leg; multiple legs recur along the readiness relation above. A real run must also record host updates, resource contention, memory and host capacity, and the total step time before judging whether the reduced waiting turns into a lower task completion time.

![Constructed timeline comparing the remaining wait after two compute windows](../public/04_CUDA_and_System_Optimization/17_offload_exposed_wait_windows.svg)

<a id="mechanism-practice"></a>

## Step 4: Compose a serial path and compute the consumer wait

The single-leg estimate, path fields, and adjacent-device checks are already given; complete the three timing quantities in `estimate_offload_path`. The inputs are ordered by the transfer direction of the same copy of data, and every leg transfers the same volume; each leg declares its source, target, data volume, effective bandwidth, setup overhead, and earliest available time; an undeclared available time is 0. The output keeps the start and end time of each leg, the pure transfer total, the final ready time, and the consumer wait; it does not simulate block-wise pipelining or predict bandwidth automatically.

The tests first check the single-leg basis, then compare the single-leg and two-leg paths, a path that becomes available late, a wait that is exactly zero, and accumulation over multiple legs. Scaling the data volume and bandwidth together should not change the result; a reverse transfer uses an explicit reverse path and does not infer write-back from a transfer-in record.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Determine the start of the current leg<br>`estimate_offload_path` | Produce `leg_start_ms` | Both the data-arrival and path-availability conditions are met | The previous leg has not finished, the next leg becomes available late, the first leg is delayed |
| TODO 2: Propagate the ready time along the path<br>`estimate_offload_path` | Produce `leg_end_ms` | Each leg accumulates duration from its own start; the data is ready only when the last leg ends | Two legs at 602 ms, three-leg accumulation, per-leg start and end times |
| TODO 3: Compute the consumer's remaining wait<br>`estimate_offload_path` | Produce `exposed_ms` | Deduct the same compute window from the final ready time, and keep the wait non-negative | Both sides of the window and the equality boundary, a delayed path, avoid per-leg repeated deduction |


```python
from math import isclose, isfinite
from numbers import Real

```


```python
def offload_transfer_estimate(size_mb, effective_bandwidth_gbps, setup_ms, compute_window_ms):
    """Estimate one one-way transfer and the ideal remaining wait, using decimal MB, GB/s, and ms."""
    values = (size_mb, effective_bandwidth_gbps, setup_ms, compute_window_ms)
    try:
        valid = all(not isinstance(value, bool) and isinstance(value, Real)
                    and isfinite(value) and value >= 0 for value in values)
    except OverflowError:
        valid = False
    if not valid or effective_bandwidth_gbps <= 0:
        raise ValueError("size and times must be finite non-negative reals; bandwidth must be positive")
    payload_ms = size_mb / effective_bandwidth_gbps
    transfer_ms = setup_ms + payload_ms
    exposed_ms = max(0, transfer_ms - compute_window_ms)
    if not isfinite(transfer_ms) or not isfinite(exposed_ms):
        raise ValueError("estimated time exceeds finite numeric range")
    return {"transfer_ms": transfer_ms, "exposed_ms": exposed_ms}


def estimate_offload_path(segments, compute_window_ms):
    """Derive the ready time and consumer wait of the same copy of data along a serial path; all times are in ms.

    segments are ordered by the data flow, and each item contains source, target, size_mb,
    effective_bandwidth_gbps, setup_ms, and an optional available_ms.
    available_ms is the absolute time at which the leg may first start moving data, and every origin is 0 at the start of this computation.
    The same copy of data does not change representation, and every leg transfers the same volume; the next leg starts only after the transfer completes.
    Does not simulate block-wise pipelining or resource contention, and does not automatically infer write-back from a transfer-in.
    """
    try:
        valid_window = (not isinstance(compute_window_ms, bool)
                        and isinstance(compute_window_ms, Real)
                        and isfinite(compute_window_ms) and compute_window_ms >= 0)
    except OverflowError:
        valid_window = False
    if not valid_window or not isinstance(segments, (list, tuple)) or not segments:
        raise ValueError("需要非空有序路径及有限非负计算窗口")
    normalized = []
    previous_target = None
    previous_size_mb = None
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("每段须使用具名字段")
        required = {"source", "target", "size_mb", "effective_bandwidth_gbps", "setup_ms"}
        if not required <= segment.keys() or set(segment) - required - {"available_ms"}:
            raise ValueError("路径字段缺失或未知")
        source, target = segment["source"], segment["target"]
        if (not isinstance(source, str) or not isinstance(target, str)
                or source not in {"nvme", "cpu", "gpu"}
                or target not in {"nvme", "cpu", "gpu"} or source == target):
            raise ValueError("需要不同的合法源与目标")
        if previous_target is not None and previous_target != source:
            raise ValueError("相邻路径必须首尾相接")
        available_ms = segment.get("available_ms", 0)
        try:
            valid_available = (not isinstance(available_ms, bool)
                               and isinstance(available_ms, Real)
                               and isfinite(available_ms) and available_ms >= 0)
        except OverflowError:
            valid_available = False
        if not valid_available:
            raise ValueError("路径可用时刻须为有限非负数")
        leg_duration_ms = offload_transfer_estimate(
            segment["size_mb"], segment["effective_bandwidth_gbps"],
            segment["setup_ms"], 0)["transfer_ms"]
        if previous_size_mb is not None and segment["size_mb"] != previous_size_mb:
            raise ValueError("同一份数据的各段传输量须相同")
        normalized.append((source, target, available_ms, leg_duration_ms))
        previous_size_mb = segment["size_mb"]
        previous_target = target

    cursor_ms = 0
    transfer_ms = 0
    timeline = []
    for source, target, available_ms, leg_duration_ms in normalized:
        # TODO 1: Satisfy both that the data has arrived and that the current path is available.
        # leg_start_ms = ???  # Use cursor_ms and available_ms; both are measured from the same time origin.
        leg_start_ms = None
        if leg_start_ms is None:
            raise NotImplementedError("请完成 TODO 1：leg_start_ms")
        # TODO 2: Complete this leg before handing the same copy of data to the next leg.
        # leg_end_ms = ???  # Use leg_start_ms and leg_duration_ms; do not let the two full transfers run in parallel.
        leg_end_ms = None
        if leg_end_ms is None:
            raise NotImplementedError("请完成 TODO 2：leg_end_ms")
        if not isfinite(leg_end_ms):
            raise ValueError("路径就绪时刻超出有限范围")
        timeline.append({"source": source, "target": target,
                         "start_ms": leg_start_ms, "end_ms": leg_end_ms})
        cursor_ms = leg_end_ms
        transfer_ms += leg_duration_ms

    # TODO 3: The consumer needs the final data when compute_window_ms ends.
    # exposed_ms = ???  # Use the final cursor_ms and compute_window_ms; deduct the whole window only once.
    exposed_ms = None
    if exposed_ms is None:
        raise NotImplementedError("请完成 TODO 3：exposed_ms")
    return {"transfer_ms": transfer_ms, "ready_ms": cursor_ms,
            "exposed_ms": exposed_ms, "timeline": timeline}

```

## Tests

```python
def test_offload_transfer_estimate():
    """Check units, hidden windows, zero-request data, scaling, and invalid inputs."""
    cases = [(1000, 10, 1, 20, 101, 81), (1000, 10, 1, 120, 101, 0),
             (1000, 10, 1, 101, 101, 0), (1000, 10, 1, 0, 101, 101),
             (0, 10, 1, 0, 1, 1), (0, 10, 0, 0, 0, 0),
             (1, 1, 0, 0, 1, 1), (2.5, 0.5, 0.25, 1.25, 5.25, 4)]
    for size, bandwidth, setup, window, transfer, exposed in cases:
        row = offload_transfer_estimate(size, bandwidth, setup, window)
        assert isclose(row["transfer_ms"], transfer, abs_tol=1e-12)
        assert isclose(row["exposed_ms"], exposed, abs_tol=1e-12)
        assert 0 <= row["exposed_ms"] <= row["transfer_ms"]
        scaled = offload_transfer_estimate(size * 4, bandwidth * 4, setup, window)
        assert isclose(scaled["transfer_ms"], transfer, abs_tol=1e-12)
        later = offload_transfer_estimate(size, bandwidth, setup, window + 1)
        assert later["exposed_ms"] <= row["exposed_ms"]
    storage = offload_transfer_estimate(1000, 2, 1, 0)
    device = offload_transfer_estimate(1000, 10, 1, 0)
    assert storage["transfer_ms"] + device["transfer_ms"] == 602
    invalid = [(-1, 10, 1, 0), (1, 0, 1, 0), (1, -2, 1, 0),
               (1, 2, -1, 0), (1, 2, 1, -1), (float("nan"), 2, 1, 0),
               (1, float("inf"), 1, 0), (1, 2, float("nan"), 0),
               (1, 2, 1, float("inf")), (True, 2, 1, 0), (1, 2, False, 0),
               ("1", 2, 1, 0), (1, None, 1, 0), (1j, 2, 1, 0),
               (1e308, 1e-308, 1, 0)]
    for args in invalid:
        try:
            offload_transfer_estimate(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError: {args}")
    print({"status": "passed", "transfer_cases": len(cases),
           "serial_two_hop_total_ms": 602, "invalid_cases": len(invalid),
           "hardware_measurement": "not_run"})



def test_offload_path_timeline():
    """Check the serial data dependency, the path availability times, and the consumer window deducted only once."""
    def leg(source, target, bandwidth, size=1000, setup=1, available=0):
        return {"source": source, "target": target, "size_mb": size,
                "effective_bandwidth_gbps": bandwidth,
                "setup_ms": setup, "available_ms": available}

    cases = [
        ([leg("cpu", "gpu", 10)], 20, 101, 101, 81, [(0, 101)]),
        ([leg("nvme", "cpu", 2), leg("cpu", "gpu", 10)],
         20, 602, 602, 582, [(0, 501), (501, 602)]),
        ([leg("nvme", "cpu", 2), leg("cpu", "gpu", 10, available=600)],
         20, 602, 701, 681, [(0, 501), (600, 701)]),
        ([leg("nvme", "cpu", 2, available=30), leg("cpu", "gpu", 10)],
         20, 602, 632, 612, [(30, 531), (531, 632)]),
        ([leg("cpu", "gpu", 10)], 101, 101, 101, 0, [(0, 101)]),
        ([leg("cpu", "gpu", 10)], 120, 101, 101, 0, [(0, 101)]),
        ([leg("gpu", "cpu", 10), leg("cpu", "nvme", 2)],
         0, 602, 602, 602, [(0, 101), (101, 602)]),
        ([leg("nvme", "cpu", 2, size=10, setup=0),
          leg("cpu", "gpu", 5, size=10, setup=0),
          leg("gpu", "cpu", 10, size=10, setup=0)],
         3, 8, 8, 5, [(0, 5), (5, 7), (7, 8)]),
        ([leg("cpu", "gpu", 10, size=0)], 0, 1, 1, 1, [(0, 1)]),
        ([leg("cpu", "gpu", 10, size=0, setup=0)], 0, 0, 0, 0, [(0, 0)]),
    ]
    for segments, window, transfer, ready, exposed, expected_times in cases:
        original = [dict(segment) for segment in segments]
        result = estimate_offload_path(segments, window)
        for key, expected in [("transfer_ms", transfer), ("ready_ms", ready),
                              ("exposed_ms", exposed)]:
            assert isclose(result[key], expected, abs_tol=1e-12), (key, result)
        assert [(row["start_ms"], row["end_ms"]) for row in result["timeline"]] == expected_times
        assert [(row["source"], row["target"]) for row in result["timeline"]] == [
            (segment["source"], segment["target"]) for segment in segments]
        assert segments == original
        scaled = [{**segment, "size_mb": segment["size_mb"] * 4,
                   "effective_bandwidth_gbps": segment["effective_bandwidth_gbps"] * 4}
                  for segment in segments]
        assert estimate_offload_path(scaled, window) == result
        assert estimate_offload_path(segments, window + 1)["exposed_ms"] <= exposed

    base = leg("cpu", "gpu", 10)
    invalid = [
        ([], 20), ("cpu->gpu", 20), ([None], 20), ([{}], 20),
        ([{**base, "source": "other"}], 20),
        ([{**base, "target": "cpu"}], 20),
        ([leg("nvme", "cpu", 2), leg("nvme", "gpu", 10)], 20),
        ([{**base, "available_ms": -1}], 20),
        ([{**base, "available_ms": True}], 20),
        ([{**base, "available_ms": float("inf")}], 20),
        ([{**base, "available_ms": 10**400}], 20),
        ([{**base, "effective_bandwidth_gbps": 0}], 20),
        ([{**base, "extra": 1}], 20),
        ([leg("nvme", "cpu", 2), leg("cpu", "gpu", 10, size=500)], 20),
        ([base], -1), ([base], True), ([base], float("nan")),
        ([base], 10**400),
        ([leg("cpu", "gpu", 1, size=1e308, setup=0, available=1e308)], 20),
    ]
    for segments, window in invalid:
        try:
            estimate_offload_path(segments, window)
        except ValueError:
            pass
        else:
            raise AssertionError("非法路径、时刻或窗口应被拒绝")
    print({"status": "passed", "path_cases": len(cases),
           "invalid_path_cases": len(invalid), "hardware_measurement": "not_run"})


test_offload_transfer_estimate()
test_offload_path_timeline()

```

---

🛑 **STOP HERE** 🛑

Complete the problem section first, then look at the reference implementation.
## Reference Code and Analysis

### Code

```python
def offload_transfer_estimate(size_mb, effective_bandwidth_gbps, setup_ms, compute_window_ms):
    """Estimate one one-way transfer and the ideal remaining wait, using decimal MB, GB/s, and ms."""
    values = (size_mb, effective_bandwidth_gbps, setup_ms, compute_window_ms)
    try:
        valid = all(not isinstance(value, bool) and isinstance(value, Real)
                    and isfinite(value) and value >= 0 for value in values)
    except OverflowError:
        valid = False
    if not valid or effective_bandwidth_gbps <= 0:
        raise ValueError("size and times must be finite non-negative reals; bandwidth must be positive")
    payload_ms = size_mb / effective_bandwidth_gbps
    transfer_ms = setup_ms + payload_ms
    exposed_ms = max(0, transfer_ms - compute_window_ms)
    if not isfinite(transfer_ms) or not isfinite(exposed_ms):
        raise ValueError("estimated time exceeds finite numeric range")
    return {"transfer_ms": transfer_ms, "exposed_ms": exposed_ms}


def estimate_offload_path(segments, compute_window_ms):
    """Derive the ready time and consumer wait of the same copy of data along a serial path; all times are in ms.

    segments are ordered by the data flow, and each item contains source, target, size_mb,
    effective_bandwidth_gbps, setup_ms, and an optional available_ms.
    available_ms is the absolute time at which the leg may first start moving data, and every origin is 0 at the start of this computation.
    The same copy of data does not change representation, and every leg transfers the same volume; the next leg starts only after the transfer completes.
    Does not simulate block-wise pipelining or resource contention, and does not automatically infer write-back from a transfer-in.
    """
    try:
        valid_window = (not isinstance(compute_window_ms, bool)
                        and isinstance(compute_window_ms, Real)
                        and isfinite(compute_window_ms) and compute_window_ms >= 0)
    except OverflowError:
        valid_window = False
    if not valid_window or not isinstance(segments, (list, tuple)) or not segments:
        raise ValueError("需要非空有序路径及有限非负计算窗口")
    normalized = []
    previous_target = None
    previous_size_mb = None
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("每段须使用具名字段")
        required = {"source", "target", "size_mb", "effective_bandwidth_gbps", "setup_ms"}
        if not required <= segment.keys() or set(segment) - required - {"available_ms"}:
            raise ValueError("路径字段缺失或未知")
        source, target = segment["source"], segment["target"]
        if (not isinstance(source, str) or not isinstance(target, str)
                or source not in {"nvme", "cpu", "gpu"}
                or target not in {"nvme", "cpu", "gpu"} or source == target):
            raise ValueError("需要不同的合法源与目标")
        if previous_target is not None and previous_target != source:
            raise ValueError("相邻路径必须首尾相接")
        available_ms = segment.get("available_ms", 0)
        try:
            valid_available = (not isinstance(available_ms, bool)
                               and isinstance(available_ms, Real)
                               and isfinite(available_ms) and available_ms >= 0)
        except OverflowError:
            valid_available = False
        if not valid_available:
            raise ValueError("路径可用时刻须为有限非负数")
        leg_duration_ms = offload_transfer_estimate(
            segment["size_mb"], segment["effective_bandwidth_gbps"],
            segment["setup_ms"], 0)["transfer_ms"]
        if previous_size_mb is not None and segment["size_mb"] != previous_size_mb:
            raise ValueError("同一份数据的各段传输量须相同")
        normalized.append((source, target, available_ms, leg_duration_ms))
        previous_size_mb = segment["size_mb"]
        previous_target = target

    cursor_ms = 0
    transfer_ms = 0
    timeline = []
    for source, target, available_ms, leg_duration_ms in normalized:
        # TODO 1: Satisfy both that the data has arrived and that the current path is available.
        # leg_start_ms = ???  # Use cursor_ms and available_ms; both are measured from the same time origin.
        leg_start_ms = max(cursor_ms, available_ms)
        if leg_start_ms is None:
            raise NotImplementedError("请完成 TODO 1：leg_start_ms")
        # TODO 2: Complete this leg before handing the same copy of data to the next leg.
        # leg_end_ms = ???  # Use leg_start_ms and leg_duration_ms; do not let the two full transfers run in parallel.
        leg_end_ms = leg_start_ms + leg_duration_ms
        if leg_end_ms is None:
            raise NotImplementedError("请完成 TODO 2：leg_end_ms")
        if not isfinite(leg_end_ms):
            raise ValueError("路径就绪时刻超出有限范围")
        timeline.append({"source": source, "target": target,
                         "start_ms": leg_start_ms, "end_ms": leg_end_ms})
        cursor_ms = leg_end_ms
        transfer_ms += leg_duration_ms

    # TODO 3: The consumer needs the final data when compute_window_ms ends.
    # exposed_ms = ???  # Use the final cursor_ms and compute_window_ms; deduct the whole window only once.
    exposed_ms = max(0, cursor_ms - compute_window_ms)
    if exposed_ms is None:
        raise NotImplementedError("请完成 TODO 3：exposed_ms")
    return {"transfer_ms": transfer_ms, "ready_ms": cursor_ms,
            "exposed_ms": exposed_ms, "timeline": timeline}

```

### Analysis

#### TODO 1: Starting a transfer requires two conditions at the same time

- When the current leg starts, it needs both the data delivered by the previous leg and an available path, so the start point is the later of the data-ready time and the path-available time; both use the same time origin.
- In the default two-leg path, the second leg starts at 501 ms; after delaying that leg's available time to 600 ms, the start point should change accordingly. The first-leg delay case also checks that the start point has not been hard-coded to zero.

#### TODO 2: Each leg accumulates duration from its own start

- The current start plus this leg's duration gives the end time, which is then handed to the next leg; two transfers of the same complete copy of data cannot simply take the longest leg or start at the same time.
- 501 ms and 101 ms connected serially make 602 ms; the three-leg accumulation and the per-leg start and end assertions can reveal missed accounting or incorrect parallelism. These times are derived from the given data volume, effective bandwidth, and available times.

#### TODO 3: The compute window offsets the final wait only once

- The consumer needs the final data when the same compute window ends, so the window is deducted only once from the final ready time, and the remaining wait is clamped at zero.
- 602 ms with a 20 ms window should leave 582 ms; deducting once per leg would incorrectly give 562 ms; the equal and longer window cases check the zero-wait boundary, and after a path delay the added wait must still be counted.


<a id="gpu-offload-experiment"></a>

## Step 5: How much round-trip cost does reducing residency require? (optional)

### 5.1 Environment and fixed workload

Use this page's CUDA PyTorch environment and the registered repository runtime; do not load models or download data. Each time, the FP32 state is initialized to 0.25 and incremented in place by 0.125 per step; one path keeps the state on the GPU, while the other, after the same update, writes it back to a preallocated pinned CPU buffer, releases the device reference, and then transfers it back to the GPU for the next step. Both paths are warmed up separately, and their order is swapped from round to round.

Compare the 4 and 32 MiB tiers: record the intermediate allocated amount, the window peak, the host buffer, and the bidirectional bytes, and measure the full per-step completion time with the host wall clock. The loop synchronizes by stage, has no independent compute window, and does not measure overlap or NVMe; initialization, pinned allocation, and the correctness comparison are outside the window, while the transfer-back allocation, transfer, synchronization, and state sampling are inside the window.


```python
RUN_MODE = "read"  # read reads an existing record; plan only shows the plan; measure executes and saves.
RUN_LABEL = "rtx5070ti_offload_path_20261111_v1"  # Use a unique label when reproducing the measurement; do not overwrite registered results.
RESULT_PATH = f"benchmarks/results/offload_path_{RUN_LABEL}.json"  # Root-level results; do not write into the Part04 subdirectory.
PAYLOAD_MIB = (4, 32)  # One FP32 state per tier, at most 3 tiers, each 1–64 MiB.
ITERATIONS = 10  # Number of updates/uses per path per round; the upper limit is 30.
WARMUP = 2  # Warmup steps for each path in each tier separately; the upper limit is 5.
REPEATS = 6  # Even number of AB/BA paired rounds in the range 4–10; all samples are kept.

```

### 5.2 Execute and save the results

Save the notebook first, then explicitly select measure. The executor loads this page's saved experiment function in a new Python subprocess, so that tensor references from the current kernel do not mix into the residency statistics; if the environment is insufficient it skips explicitly and saves nothing, and a runtime exception fails directly. Existing results are refused for overwrite before the GPU starts.

Each path restarts from the same input, warms up, and then measures; the write-back releases only after it completes, and the transfer back enters the next update only after it completes. Intermediate state is recorded step by step, the peak is read before the full correctness comparison, and the accumulated value of every element is checked at the end of each loop.


```python
def measure_offload_paths(payload_mib, iterations, warmup, repeats):
    """Compare the residency path and the synchronous CPU round-trip path for the same FP32 update in an independent process."""
    import gc
    import platform
    import sys
    import time
    import torch

    if (not isinstance(payload_mib, (list, tuple)) or not payload_mib
            or len(payload_mib) > 3 or len(set(payload_mib)) != len(payload_mib)
            or any(type(size) is not int or not 1 <= size <= 64 for size in payload_mib)):
        raise ValueError("payload_mib需要1至3个不同的1–64 MiB整数")
    for value, low, high in ((iterations, 1, 30), (warmup, 1, 5), (repeats, 4, 10)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError("迭代、预热或配对轮数超出有界范围")
    if repeats % 2:
        raise ValueError("配对轮数须为偶数")
    if not torch.cuda.is_available():
        return {"status": "skipped", "reason": "cuda_unavailable"}
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    # Warm up the context; do not count initialization in the candidate path.
    probe = torch.ones(1, device=device)
    probe.add_(0.125)
    torch.cuda.synchronize(device)
    del probe
    gc.collect()
    torch.cuda.empty_cache()
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if free_bytes < (4 * max(payload_mib) + 64) * 1024**2:
        return {"status": "skipped", "reason": "insufficient_free_device_memory"}
    runtime = {"python": sys.version, "platform": platform.platform(),
               "torch": torch.__version__, "torch_cuda": torch.version.cuda,
               "device": torch.cuda.get_device_name(device),
               "capability": list(torch.cuda.get_device_capability(device)),
               "allocator_backend": torch.cuda.get_allocator_backend(),
               "device_total_bytes": total_bytes}

    def run_path(name, size_mib, steps):
        """Fixed input and in-place update; measure the complete serial loop at the same completion boundary."""
        x = host = None
        try:
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            baseline = torch.cuda.memory_allocated(device)
            setup_start = time.perf_counter()
            elements = size_mib * 1024**2 // 4
            x = torch.full((elements,), 0.25, dtype=torch.float32, device=device)
            if name == "cpu_roundtrip":
                # Preallocate the pinned buffer; do not pin again on every round trip.
                host = torch.empty(elements, dtype=torch.float32, pin_memory=True)
            torch.cuda.synchronize(device)
            setup_ms = (time.perf_counter() - setup_start) * 1000
            torch.cuda.reset_peak_memory_stats(device)
            samples = []
            started = time.perf_counter()
            for step in range(steps):
                x.add_(0.125)
                torch.cuda.synchronize(device)
                active = torch.cuda.memory_allocated(device) - baseline
                if name == "cpu_roundtrip":
                    host.copy_(x, non_blocking=False)
                    # Delete the last device reference after the blocking write-back completes; do not empty_cache inside the timing.
                    x = None
                released = torch.cuda.memory_allocated(device) - baseline
                reserved = torch.cuda.memory_reserved(device)
                if name == "cpu_roundtrip":
                    x = torch.empty(elements, dtype=torch.float32, device=device)
                    x.copy_(host, non_blocking=False)
                torch.cuda.synchronize(device)
                ready = torch.cuda.memory_allocated(device) - baseline
                samples.append({"step": step + 1, "active_allocated_bytes": active,
                                "between_uses_allocated_bytes": released,
                                "between_uses_reserved_bytes": reserved,
                                "ready_allocated_bytes": ready})
            completion_ms = (time.perf_counter() - started) * 1000 / steps
            peak = torch.cuda.max_memory_allocated(device) - baseline
            peak_reserved = torch.cuda.max_memory_reserved(device)
            # The full numerical check runs after timing and peak sampling, to avoid temporary comparison tensors polluting the peak.
            expected = 0.25 + steps * 0.125
            correct = bool(torch.all(x == expected).item())
            if not correct:
                raise AssertionError("往返数据或更新次数不一致")
            return {"name": name, "completion_ms_per_step": completion_ms,
                    "setup_ms": setup_ms, "correctness": "passed",
                    "baseline_allocated_bytes": baseline,
                    "peak_allocated_delta_bytes": peak,
                    "peak_reserved_bytes": peak_reserved,
                    "host_buffer_bytes": size_mib * 1024**2 if host is not None else 0,
                    "d2h_bytes_per_step": size_mib * 1024**2 if host is not None else 0,
                    "h2d_bytes_per_step": size_mib * 1024**2 if host is not None else 0,
                    "expected_final_value": expected, "samples": samples}
        finally:
            x = host = None
            gc.collect()
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

    rows = []
    for size_mib in payload_mib:
        for name in ("gpu_resident", "cpu_roundtrip"):
            run_path(name, size_mib, warmup)
        pairs = []
        for repeat in range(1, repeats + 1):
            order = (["gpu_resident", "cpu_roundtrip"] if repeat % 2
                     else ["cpu_roundtrip", "gpu_resident"])
            paths = [run_path(name, size_mib, iterations) for name in order]
            by_name = {path["name"]: path for path in paths}
            ratio = (by_name["cpu_roundtrip"]["completion_ms_per_step"]
                     / by_name["gpu_resident"]["completion_ms_per_step"])
            pairs.append({"repeat": repeat, "order": order, "paths": paths,
                          "roundtrip_over_resident": ratio})
        rows.append({"payload_mib": size_mib, "payload_bytes": size_mib * 1024**2,
                     "pairs": pairs})
    return {"status": "measured", "evidence_scope": "local_serial_residency_transfer",
            "runtime": runtime,
            "protocol": {"dtype": "float32", "initial_value": 0.25, "increment": 0.125,
                         "timing": "host_wall_clock_synchronized_each_stage",
                         "host_buffer": "pinned_preallocated_outside_timing",
                         "input_initialization_in_timing": False,
                         "reload_allocation_in_timing": True,
                         "memory_sampling_in_timing": True,
                         "overlap": False, "nvme": False},
            "config": {"payload_mib": list(payload_mib), "iterations": iterations,
                       "warmup": warmup, "repeats": repeats}, "rows": rows}

```


```python
def run_offload_experiment(mode, label, relative_path, payload_mib, iterations, warmup, repeats):
    """The plan does not call the GPU; the measurement runs in a new subprocess and saves exclusively after success."""
    import hashlib
    import json
    import re
    import subprocess
    import sys
    from datetime import datetime, timezone
    from tools.project_runtime import resolve_project_root, save_json_record_once

    if mode not in {"plan", "measure", "read"}:
        raise ValueError("模式须为plan、measure或read")
    if (not isinstance(payload_mib, (list, tuple)) or not 1 <= len(payload_mib) <= 3
            or any(type(size) is not int or not 1 <= size <= 64 for size in payload_mib)
            or len(set(payload_mib)) != len(payload_mib)):
        raise ValueError("需要1至3个不同的1–64 MiB整数")
    for value, low, high in ((iterations, 1, 30), (warmup, 1, 5), (repeats, 4, 10)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError("迭代配置超界")
    if repeats % 2:
        raise ValueError("配对轮数须为偶数")
    root = resolve_project_root()
    notebook = json.loads((root / "04_CUDA_and_System_Optimization/17_Heterogeneous_Training_CPU_Offload_NVMe_Offload.ipynb").read_text(encoding="utf-8"))

    def saved_source(cell_id):
        """Load the definitions already saved on this page by fixed cell identity; do not execute the problem or recursively start the launcher."""
        cells = [cell for cell in notebook["cells"] if cell.get("id") == cell_id]
        if len(cells) != 1:
            raise ValueError("缺少唯一实验定义，请先保存Notebook")
        return "".join(cells[0]["source"])

    helpers = {}
    exec(saved_source("offload-read-functions"), helpers)
    _, target = helpers["offload_record_path"](relative_path)
    if mode == "plan":
        return {"status": "plan", "gpu_executed": False, "result_path": str(target),
                "payload_mib": list(payload_mib), "iterations": iterations,
                "warmup": warmup, "repeats": repeats}
    if mode == "read":
        return helpers["read_offload_record"](relative_path, label)
    if (not isinstance(label, str) or label == "replace_with_unique_label"
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", label) is None
            or label not in target.stem):
        raise ValueError("实测需唯一合法标签，且文件名包含该标签")
    if target.exists():
        raise FileExistsError("结果已存在，测量前请更换标签与路径")
    source = saved_source("offload-gpu-functions")
    arguments = repr((list(payload_mib), iterations, warmup, repeats))
    command = source + "\nimport json\nprint(json.dumps(measure_offload_paths(*" + arguments + ")))\n"
    completed = subprocess.run([sys.executable, "-c", command], cwd=root,
                               capture_output=True, text=True, check=False, timeout=180)
    if completed.returncode:
        raise RuntimeError("GPU子进程失败：\n" + completed.stderr + completed.stdout)
    record = json.loads(completed.stdout)
    if record["status"] == "skipped":
        return record
    record.update({"schema_version": "cuda-offload-path/v1", "run_label": label,
                   "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                   "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
                   "isolation": "fresh_python_subprocess"})
    helpers["validate_offload_record"](record)
    save_json_record_once(target, record)
    return {"status": "saved", "result_path": str(target), "run_label": label}


if RUN_MODE != "read":
    execution_status = run_offload_experiment(
        RUN_MODE, RUN_LABEL, RESULT_PATH, PAYLOAD_MIB, ITERATIONS, WARMUP, REPEATS)
    print(execution_status)
    if execution_status["status"] == "skipped":
        print("SKIPPED: 本次没有形成GPU搬运证据")
else:
    print("read：未执行GPU；继续运行5.3读取。")

```

### 5.3 Read and check the results

After configuring the existing label and path and selecting read, run only this subsection; there is no need to execute 5.2. The read function checks all tiers, the pairing order, the state, and the bidirectional bytes against the record's own configuration, then recomputes the ratio from the raw times; it first shows the environment and protocol, then lists all rounds and the median of each path.


```python
def offload_record_path(relative_path):
    """Only resolve a JSON under the repository root's benchmarks/results; do not create directories."""
    from pathlib import Path
    from tools.project_runtime import resolve_project_root

    root = resolve_project_root()
    supplied = Path(relative_path)
    target = (root / supplied).resolve()
    if (supplied.is_absolute() or target.suffix != ".json"
            or not target.is_relative_to((root / "benchmarks/results").resolve())):
        raise ValueError("结果须为根benchmarks/results内的相对JSON路径")
    return root, target


def validate_offload_record(record):
    """Recompute the transferred volume, residency, and time ratios from the raw rounds; do not presuppose that a speedup must exist."""
    import math

    def require(condition, message):
        """Reject explicitly when the record is incomplete or semantically inconsistent."""
        if not condition:
            raise ValueError(message)

    require(record.get("schema_version") == "cuda-offload-path/v1"
            and record.get("status") == "measured", "需要已测的卸载路径记录")
    require(record.get("evidence_scope") == "local_serial_residency_transfer"
            and record.get("isolation") == "fresh_python_subprocess", "证据范围或进程隔离不符")
    require(isinstance(record.get("run_label"), str) and bool(record["run_label"]), "缺少标签")
    sha = record.get("source_sha256", "")
    require(isinstance(sha, str) and len(sha) == 64
            and all(char in "0123456789abcdef" for char in sha), "源实现身份无效")
    config = record["config"]
    sizes, count = config["payload_mib"], config["repeats"]
    require(isinstance(sizes, list) and 1 <= len(sizes) <= 3
            and all(type(size) is int and 1 <= size <= 64 for size in sizes)
            and len(set(sizes)) == len(sizes), "数据量超界或重复")
    require(type(count) is int and 4 <= count <= 10 and count % 2 == 0, "配对轮数无效")
    for key, maximum in (("iterations", 30), ("warmup", 5)):
        require(type(config[key]) is int and 1 <= config[key] <= maximum, "迭代配置无效")
    protocol = {"dtype": "float32", "initial_value": 0.25, "increment": 0.125,
                "timing": "host_wall_clock_synchronized_each_stage",
                "host_buffer": "pinned_preallocated_outside_timing",
                "input_initialization_in_timing": False,
                "reload_allocation_in_timing": True, "memory_sampling_in_timing": True,
                "overlap": False, "nvme": False}
    require(record["protocol"] == protocol, "计时或数据协议不匹配")
    for key in ("torch", "torch_cuda", "device", "allocator_backend", "python"):
        require(isinstance(record["runtime"].get(key), str) and bool(record["runtime"][key]),
                "缺少环境字段")
    require([row["payload_mib"] for row in record["rows"]] == sizes, "工作负载档位不完整")
    for row in record["rows"]:
        payload = row["payload_mib"] * 1024**2
        require(row["payload_bytes"] == payload and len(row["pairs"]) == count, "字节数或轮次不完整")
        for index, pair in enumerate(row["pairs"], 1):
            order = (["gpu_resident", "cpu_roundtrip"] if index % 2
                     else ["cpu_roundtrip", "gpu_resident"])
            require(pair["repeat"] == index and pair["order"] == order
                    and [path["name"] for path in pair["paths"]] == order, "配对次序不匹配")
            by_name = {}
            for path in pair["paths"]:
                name = path["name"]
                by_name[name] = path
                for key in ("completion_ms_per_step", "setup_ms"):
                    value = path[key]
                    require(type(value) in (int, float) and math.isfinite(value)
                            and (value > 0 if key == "completion_ms_per_step" else value >= 0),
                            "时间须为有限有效数")
                require(path["correctness"] == "passed"
                        and path["expected_final_value"] == 0.25 + config["iterations"] * 0.125,
                        "数据或更新次数未通过")
                for key in ("baseline_allocated_bytes", "peak_allocated_delta_bytes",
                            "peak_reserved_bytes", "host_buffer_bytes",
                            "d2h_bytes_per_step", "h2d_bytes_per_step"):
                    require(type(path[key]) is int and path[key] >= 0, "内存或流量须为整数字节")
                require(path["peak_allocated_delta_bytes"] >= payload, "峰值遗漏活跃张量")
                moved = payload if name == "cpu_roundtrip" else 0
                require(all(path[key] == moved for key in
                            ("host_buffer_bytes", "d2h_bytes_per_step", "h2d_bytes_per_step")),
                        "主机缓冲或双向搬运字节不一致")
                require(len(path["samples"]) == config["iterations"], "状态样本不完整")
                for step, sample in enumerate(path["samples"], 1):
                    require(sample["step"] == step, "状态样本次序错误")
                    for key in ("active_allocated_bytes", "between_uses_allocated_bytes",
                                "between_uses_reserved_bytes", "ready_allocated_bytes"):
                        require(type(sample[key]) is int and sample[key] >= 0, "状态须为整数字节")
                    require(sample["active_allocated_bytes"] == payload
                            and sample["ready_allocated_bytes"] == payload
                            and sample["between_uses_allocated_bytes"] == (0 if moved else payload),
                            "引用释放或调回驻留关系不符")
            ratio = (by_name["cpu_roundtrip"]["completion_ms_per_step"]
                     / by_name["gpu_resident"]["completion_ms_per_step"])
            require(type(pair["roundtrip_over_resident"]) in (int, float)
                    and math.isclose(pair["roundtrip_over_resident"], ratio, rel_tol=1e-12),
                    "配对时间比不一致")
    return record


def read_offload_record(relative_path, label):
    """Read independently from the configured path, without running 5.2 or importing the GPU framework."""
    import json

    _, path = offload_record_path(relative_path)
    record = validate_offload_record(json.loads(path.read_text(encoding="utf-8")))
    if record["run_label"] != label:
        raise ValueError("配置标签与记录标签不一致")
    return record


def display_offload_record(record):
    """Show the protocol first, then display all pairs and the median recomputed per path."""
    from statistics import median

    if record["status"] != "measured":
        print(record)
        if record["status"] == "skipped":
            print("SKIPPED: 本次没有形成GPU搬运证据")
        return
    validate_offload_record(record)
    print({"run_label": record["run_label"], "status": record["status"],
           "scope": record["evidence_scope"], "runtime": record["runtime"],
           "protocol": record["protocol"], "config": record["config"]})
    print("MiB | 轮次 | 先后顺序 | 驻留ms/步 | 往返ms/步 | 往返/驻留")
    for row in record["rows"]:
        for pair in row["pairs"]:
            paths = {path["name"]: path for path in pair["paths"]}
            print(row["payload_mib"], pair["repeat"], "→".join(pair["order"]),
                  round(paths["gpu_resident"]["completion_ms_per_step"], 6),
                  round(paths["cpu_roundtrip"]["completion_ms_per_step"], 6),
                  round(pair["roundtrip_over_resident"], 3), sep=" | ")
    print("MiB | 路径 | 中位ms/步 | 中间allocated MiB | 峰值增量MiB | 主机缓冲MiB | 双向MiB/步")
    for row in record["rows"]:
        for name in ("gpu_resident", "cpu_roundtrip"):
            paths = [next(path for path in pair["paths"] if path["name"] == name)
                     for pair in row["pairs"]]
            print(row["payload_mib"], name,
                  round(median(path["completion_ms_per_step"] for path in paths), 6),
                  median(sample["between_uses_allocated_bytes"] for path in paths
                         for sample in path["samples"]) / 1024**2,
                  median(path["peak_allocated_delta_bytes"] for path in paths) / 1024**2,
                  paths[0]["host_buffer_bytes"] / 1024**2,
                  (paths[0]["d2h_bytes_per_step"] + paths[0]["h2d_bytes_per_step"]) / 1024**2,
                  sep=" | ")

```


```python
if RUN_MODE == "read":
    display_offload_record(read_offload_record(RESULT_PATH, RUN_LABEL))
else:
    print("尚未读取；测量保存后改为read，并重新运行5.1配置与5.3。")

```

### 5.4 Interpret the results and applicable conditions

First check the correctness and bidirectional traffic of both paths, then compare the intermediate allocated value and the peak: after write-back, releasing the device tensor reduces residency between two uses, but the transfer back still needs to hold a state of the same size. The reserved value records the space managed by the allocator; releasing a tensor does not require it to drop immediately; for the definition, see [PyTorch memory management](https://docs.pytorch.org/docs/2.11/notes/cuda.html#memory-management).

The time ratio is "round trip / resident" per round; a value greater than 1 means the round trip is slower. Compute the ratio round by round first, then take the median; the two columns' median times cannot directly replace it. Here stages are synchronized, the host buffer is preallocated outside the timing, and the transfer-back allocation, transfer, synchronization, and state sampling are inside the timing; the synchronization conditions in the [PyTorch transfer notes](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html) are also an interpretation boundary—overlap cannot be inferred from non_blocking alone.

On 2026-11-11, with an RTX 5070 Ti Laptop, PyTorch 2.11.0+cu128, and the native allocator, all pairs in both tiers passed the full accumulated-value and state checks. Each path ran 10 steps per round, with 2 warmup steps each, over 6 AB/BA rounds; the [full record](../../benchmarks/results/offload_path_rtx5070ti_offload_path_20261111_v1.json) keeps all rounds and per-step samples. The median paired time ratio is 3.387 for 4 MiB and 20.676 for 32 MiB; the small loop is affected by synchronization, sampling, and host jitter, so these two ratios are not extrapolated as pure link performance.

The round trip reduces intermediate residency, not the window peak; the cost includes the host buffer and the bidirectional transfer per step. There is no independent computation to hide the transfer, so this example cannot evaluate CPU updates, NVMe, overlap, or the capacity benefit of full training; those questions require separate validation with the corresponding workload.

| State size / path | Full-time median (ms/step) | Intermediate allocated (MiB) | Window peak increment (MiB) | Host buffer (MiB) | Bidirectional transfer (MiB/step) |
| --- | --- | --- | --- | --- | --- |
| 4 MiB / GPU resident | 0.257571 | 4 | 4 | 0 | 0 |
| 4 MiB / CPU round trip | 0.871606 | 0 | 4 | 4 | 8 |
| 32 MiB / GPU resident | 0.251985 | 32 | 32 | 0 | 0 |
| 32 MiB / CPU round trip | 5.101446 | 0 | 32 | 32 | 64 |

## Related Reading

To judge whether the window is truly usable, continue by checking the data dependency and buffer lifetime, then compare the total completion time.

- [10 Streams and Host Transfer](./10_PyTorch_CUDA_Streams_and_Transfer.md): transfer readiness, consumption, and reuse events.
- [15 Communication-Computation Overlap](./15_Communication_Computation_Overlap_Advanced_Scheduling.md): overlap, exposed wait, and stage contention.
