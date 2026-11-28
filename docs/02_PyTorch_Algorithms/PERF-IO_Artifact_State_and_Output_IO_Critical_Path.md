# PERF-IO. Artifact State and Output IO Critical Path | 模型产物、状态传输与输出回写的 I/O 关键路径

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `artifact loading` `state transfer` `output write-back` | **Audience:** system performance learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PERF-IO_Artifact_State_and_Output_IO_Critical_Path.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Model files usually affect the first load; inputs are moved batch by batch; runtime state may migrate between devices; outputs and checkpoints must also be written back. Only I/O that blocks subsequent work extends the completion time.

Split I/O by object and occurrence frequency, then judge which transfers are covered by computation and which cause waiting or queue backpressure.

**Keywords:** service time, overlap window, exposed wait, finite queue, backpressure

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [BASE-CPU](../guide.md#base-cpu) to run the [Step 4 problems and tests](#mechanism-practice).
- **GPU measurement:** read [Step 5](#gpu-experiment); the environment and fixed workload are described in its 5.1.
## Prerequisite Reading

First become familiar with inputs, paths, and host–device movement, so that each type of I/O object can be distinguished.

- [PERF-INPUT: DataLoader, Packing, and Input Movement Performance](./PERF-INPUT_Training_Input_Pipeline_Performance.md): understand input objects and the H2D path.
- [Part 00 · 04 Configuration, Paths, and Data Entry](../00_Prerequisites/04_Python_Config_and_Data_Entry.md): understand paths, manifests, and artifacts.
- [Part 01 · 07 CPU/GPU Heterogeneous Scheduling](../01_Hardware_Math_and_Systems/07_CPU_GPU_Heterogeneous_Scheduling.md): understand hosts, devices, and movement dependencies.
## Step 1: First split I/O by object and lifecycle

Inputs, model artifacts, runtime state, and outputs have different lifecycles. Model weights are usually read and placed at cold start; KV Cache, activations, or metadata may be transferred every round or at a stage handoff; output tokens, logs, and checkpoints are written back at different frequencies. When the object and frequency are unclear, a single bandwidth number cannot explain the end-to-end effect.

| Object | Typical lifecycle | Main path | Primary evidence |
| --- | --- | --- | --- |
| Input | Every batch or every request | Storage / memory → CPU → GPU | Bytes, frequency, batch-fetch and H2D waiting |
| Model artifact | Cold start, reload, or version switch | Storage → CPU → GPU | Time to first availability, deserialization, and placement |
| Runtime state | Every step, every token, or stage handoff | GPU ↔ GPU / CPU / remote | Transfer time, dependency, and exposed time |
| Output | Every token, every request, or periodic save | GPU / CPU → network or storage | Write-back queue, flush, and backpressure |

![Four types of I/O objects and their lifecycles](../public/02_PyTorch_Algorithms/perf_io_object_lifecycle.svg)
## Step 2: How byte volume, bandwidth, and operation count determine service time

Let one operation move $D$ bytes, with effective path bandwidth $B$ GB/s and fixed overhead $a$ milliseconds. Here GB uses decimal $10^9$ Byte; the single-service time $S$ is expressed in milliseconds, and the model is:

$$
S=a+\frac{D}{10^9B}\times10^3.
$$

$D\ge0$, $B>0$, $a\ge0$. A zero-byte operation may still incur fixed overhead; encoding/decoding or format conversion can be listed as a separate stage and must not be both counted in the measured bandwidth and added again as fixed overhead. The model gives an estimate under the current assumptions and does not include all queuing and resource contention.

If operations of the same kind occur $f$ times in the analyzed workload, the cumulative traffic is $fD$ and the cumulative service amount is $fS$. When operations overlap, the cumulative service amount is not equal to the workload completion time.

| Input | What must be clarified before use | Common misjudgment |
| --- | --- | --- |
| Byte volume $D$ | Bytes moved on the actual path, not the number of logical elements of the object | Ignoring repeated reads, format conversion, and compression |
| Effective bandwidth $B$ | Storage tier, read/write direction, and measurement scope | Applying the hardware nominal bandwidth to every path |
| Fixed overhead $a$ | Call, connection, or other fixed cost per operation | Counting only bytes for high-frequency small-object operations |
| Count $f$ | Number of occurrences within the specified workload | Using one cold start to replace the steady-state per-step cost |
## Step 3: How the overlap window and a finite queue change waiting

Let the service time be $S$ and the work window that starts at the same time and is allowed to execute independently be $W$, both in the same unit. If subsequent computation must first wait for this I/O, this computation cannot hide the I/O; if independent work can run in parallel, the local exposed tail $E$ is:

$$
E=\begin{cases}
S,&\text{I/O must finish before the compared computation can execute},\\
\max(0,S-W),&\text{independent work and I/O start together and can run in parallel}.
\end{cases}
$$

This formula assumes that the shared overlap window is not reused and that durations do not change with concurrent contention. The tails of multiple events may occur at the same time, and adding them separately does not automatically give the global critical path; the completion time must still be reconstructed from the real dependencies.

Output write-back is also subject to a finite-capacity limit. Let the $i$-th object be ready at $r_i$ and actually enqueued at $u_i$; let the start and completion times of the single-channel service be $v_i,d_i$, the service time be $s_i$, and the queue capacity $K$ include objects being served and objects waiting. When capacity is not full, $u_i=r_i$; when full, it waits for the earliest occupant to finish. The backpressure wait $q_i$ and the service times satisfy:

$$
q_i=u_i-r_i,\qquad
v_i=\max(u_i,d_{i-1}),\qquad d_i=v_i+s_i,\quad d_0=0.
$$

In the model, the $i$-th production takes $p_i$, and the producer continues producing after completing the previous enqueue, so $r_i=u_{i-1}+p_i$, with initial $u_0=0$. A larger capacity can absorb bursts but cannot raise the long-term service capability of a single channel.

| Case | Change in waiting | Evidence to keep checking |
| --- | --- | --- |
| No independent work window | This service is fully exposed | Whether there is other work that can be done first |
| Window sufficient and no contention | Local exposure can drop to zero | Whether the whole completion time is shortened |
| Queue not yet full | The producer continues, and output waiting accumulates | Number of unfinished objects and tail completion time |
| Sustained supply faster than write-back | Production is delayed after the queue fills | Backpressure, throughput, and additional buffer occupancy |

![I/O and the exposed tail at the same time ratio](../public/02_PyTorch_Algorithms/perf_io_critical_path_timeline.svg)
<a id="mechanism-practice"></a>

## Step 4: Compute service time, the local tail, and finite-queue backpressure

The problems use deterministic bytes, bandwidth, counts, and stage times. The skeleton handles field validation and object classification, and you complete the single-service time, the hideable portion, and the enqueue and service times when the queue is full. `total_exposed_ms` in the summary is only a sum estimate of event tails; it can be used as the total latency only when the tails do not overlap and the dependencies allow addition.

| TODO / function | Mechanism the learner implements | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Compute the service time<br>`io_service_time_ms` | Divide bytes by bandwidth, convert to milliseconds, and add fixed overhead | GB/s is decimal; bytes are a non-negative integer, and bandwidth is finite and positive | Known unit conversion, zero bytes, and non-finite input |
| TODO 2: Compute the local exposed tail<br>`exposed_io_time_ms` | Decide the hideable portion by dependency | The result lies between zero and the service time; a blocking path hides nothing | Fully exposed, partially hidden, and window equal to service time |
| TODO 3: Advance the finite queue<br>`simulate_output_backpressure` | Compute enqueue, backpressure, and serial service start times | Capacity includes the object being served; subsequent production shifts after waiting | Capacity 1/2, equal service boundaries, zero time, and invalid input |

```python
from collections import defaultdict
import math

```


```python
VALID_IO_OBJECTS = {"input", "artifact", "state", "output"}

def io_service_time_ms(num_bytes: int, bandwidth_gbps: float, fixed_latency_ms: float = 0.0) -> float:
    """Compute the ideal service time of one I/O operation."""
    if not isinstance(num_bytes, int) or isinstance(num_bytes, bool) or num_bytes < 0:
        raise ValueError("字节量必须为非负整数")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
           for x in (bandwidth_gbps, fixed_latency_ms)) or bandwidth_gbps <= 0 or fixed_latency_ms < 0:
        raise ValueError("字节、带宽或固定延迟非法")
    # TODO 1: Compute the I/O service time.
    # transfer_ms = ???
    # service_ms = ???
    raise NotImplementedError("TODO 1：请计算服务时间")
    return service_ms


def exposed_io_time_ms(service_ms: float, overlap_window_ms: float, *, blocking_dependency: bool) -> float:
    """Compute the time one I/O operation exposes on the critical path."""
    if type(blocking_dependency) is not bool:
        raise ValueError("依赖开关必须为布尔值")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0
           for x in (service_ms, overlap_window_ms)):
        raise ValueError("时间不能为负数")
    # TODO 2: Compute the exposed I/O.
    # hidden_ms = ???
    # exposed_ms = ???
    raise NotImplementedError("TODO 2：请计算局部暴露尾部")
    return exposed_ms


def io_critical_path_ledger(events: list[dict]) -> dict:
    """Accumulate event traffic and local tails; do not reconstruct the global critical path."""
    by_object = defaultdict(lambda: {"bytes": 0, "service_ms": 0.0, "exposed_ms": 0.0})
    for event in events:
        object_type = event["object"]
        frequency = event.get("frequency", 1)
        if object_type not in VALID_IO_OBJECTS or not isinstance(frequency, int) or isinstance(frequency, bool) or frequency <= 0:
            raise ValueError("I/O 对象或频率非法")
        service_ms = io_service_time_ms(
            event["bytes"], event["bandwidth_gbps"], event.get("fixed_latency_ms", 0.0)
        )
        exposed_ms = exposed_io_time_ms(
            service_ms, event.get("overlap_window_ms", 0.0),
            blocking_dependency=event.get("blocking_dependency", True),
        )
        by_object[object_type]["bytes"] += event["bytes"] * frequency
        by_object[object_type]["service_ms"] += service_ms * frequency
        by_object[object_type]["exposed_ms"] += exposed_ms * frequency
    return {
        "by_object": dict(by_object),
        "total_bytes": sum(item["bytes"] for item in by_object.values()),
        "total_service_ms": sum(item["service_ms"] for item in by_object.values()),
        "total_exposed_ms": sum(item["exposed_ms"] for item in by_object.values()),
    }


def simulate_output_backpressure(
    produce_intervals_ms: list[float], service_times_ms: list[float], queue_capacity: int,
) -> list[dict[str, float]]:
    """Simulate a single write-back channel; capacity includes the object being served, and backpressure delays subsequent production."""
    if not isinstance(queue_capacity, int) or isinstance(queue_capacity, bool) or queue_capacity <= 0:
        raise ValueError("queue_capacity 必须为正整数")
    if not produce_intervals_ms or len(produce_intervals_ms) != len(service_times_ms):
        raise ValueError("生产间隔与服务时间必须为等长非空序列")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0
           for values in (produce_intervals_ms, service_times_ms) for value in values):
        raise ValueError("时间不能为负数")
    producer_clock = 0.0
    departures: list[float] = []
    records = []
    for interval_ms, service_ms in zip(produce_intervals_ms, service_times_ms):
        ready_ms = producer_clock + interval_ms
        departures = [value for value in departures if value > ready_ms]
        # TODO 3: Advance the finite queue.
        # admitted_ms = ???
        # queue_wait_ms = ???
        # service_start_ms = ???
        raise NotImplementedError("TODO 3：请推进有限队列")
        departures = [value for value in departures if value > admitted_ms]
        service_end_ms = service_start_ms + service_ms
        departures.append(service_end_ms)
        producer_clock = admitted_ms
        records.append({
            "ready_ms": ready_ms, "admitted_ms": admitted_ms, "queue_wait_ms": queue_wait_ms,
            "service_start_ms": service_start_ms, "service_end_ms": service_end_ms,
        })
    return records
```

## Tests

```python
def test_service_time_units_and_invalid_input():
    """Service time must use consistent units and reject invalid bandwidth."""
    assert math.isclose(io_service_time_ms(1_000_000_000, 1.0, 2.0), 1002.0)
    assert io_service_time_ms(0, 10.0, 0.5) == 0.5
    try:
        io_service_time_ms(1, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("零带宽必须报错")


def test_exposed_time():
    """A blocking dependency is fully exposed; a non-blocking path exposes only the tail beyond the window."""
    assert exposed_io_time_ms(8, 20, blocking_dependency=True) == 8
    assert exposed_io_time_ms(8, 20, blocking_dependency=False) == 0
    assert exposed_io_time_ms(12, 5, blocking_dependency=False) == 7


def test_ledger_frequency_and_objects():
    """The object ledger must be expanded by category and frequency."""
    events = [
        {"object": "artifact", "bytes": 1_000_000_000, "bandwidth_gbps": 1.0,
         "frequency": 1, "blocking_dependency": True},
        {"object": "state", "bytes": 100_000_000, "bandwidth_gbps": 10.0,
         "frequency": 4, "overlap_window_ms": 6.0, "blocking_dependency": False},
    ]
    ledger = io_critical_path_ledger(events)
    assert ledger["total_bytes"] == 1_400_000_000
    assert math.isclose(ledger["by_object"]["artifact"]["exposed_ms"], 1000.0)
    assert math.isclose(ledger["by_object"]["state"]["service_ms"], 40.0)
    assert math.isclose(ledger["by_object"]["state"]["exposed_ms"], 16.0)


def test_backpressure_capacity_and_overload():
    """A finite queue can absorb only short bursts; sustained overload must apply backpressure to the producer."""
    capacity_one = simulate_output_backpressure([2, 2, 2], [5, 5, 5], 1)
    capacity_two = simulate_output_backpressure([2, 2, 2], [5, 5, 5], 2)
    assert [item["queue_wait_ms"] for item in capacity_one] == [0.0, 3.0, 3.0]
    assert [item["queue_wait_ms"] for item in capacity_two] == [0.0, 0.0, 1.0]
    assert sum(item["queue_wait_ms"] for item in capacity_two) < sum(
        item["queue_wait_ms"] for item in capacity_one
    )


def test_backpressure_invalid_input():
    """An empty sequence, inconsistent lengths, and invalid capacity must raise an error."""
    invalid_cases = [([], [], 1), ([1], [1, 2], 1), ([1], [1], 0)]
    for intervals, services, capacity in invalid_cases:
        try:
            simulate_output_backpressure(intervals, services, capacity)
        except ValueError:
            pass
        else:
            raise AssertionError("非法队列输入必须报错")


def _expect_io_error(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("非法数据未被拒绝")


def test_nonfinite_values_and_strict_counts():
    for bad in (float("nan"), float("inf"), -1, True):
        _expect_io_error(io_service_time_ms, 1, bad)
        _expect_io_error(exposed_io_time_ms, bad, 1, blocking_dependency=False)
        _expect_io_error(simulate_output_backpressure, [bad], [1], 1)
    for bad in (1.5, True, -1):
        _expect_io_error(io_service_time_ms, bad, 1)
    for bad in (0, 1.5, True):
        _expect_io_error(simulate_output_backpressure, [1], [1], bad)
    _expect_io_error(io_critical_path_ledger, [{"object": "output", "bytes": 1,
                     "bandwidth_gbps": 1, "frequency": True}])


def test_zero_time_and_exact_service_boundary():
    zero = simulate_output_backpressure([0, 0], [0, 0], 1)
    assert all(all(value == 0 for value in row.values()) for row in zero)
    equal = simulate_output_backpressure([2, 5], [5, 5], 1)
    assert equal[1]["ready_ms"] == equal[0]["service_end_ms"] == 7
    assert equal[1]["queue_wait_ms"] == 0
    assert exposed_io_time_ms(5, 5, blocking_dependency=False) == 0


def test_empty_ledger_and_backpressure_propagation():
    ledger = io_critical_path_ledger([])
    assert ledger["total_bytes"] == ledger["total_service_ms"] == ledger["total_exposed_ms"] == 0
    rows = simulate_output_backpressure([2, 2, 2], [5, 5, 5], 1)
    assert [x["ready_ms"] for x in rows] == [2, 4, 9]
    assert [x["admitted_ms"] for x in rows] == [2, 7, 12]
    assert [x["service_end_ms"] for x in rows] == [7, 12, 17]


test_service_time_units_and_invalid_input()
test_exposed_time()
test_ledger_frequency_and_objects()
test_backpressure_capacity_and_overload()
test_backpressure_invalid_input()
test_nonfinite_values_and_strict_counts()
test_zero_time_and_exact_service_boundary()
test_empty_ledger_and_backpressure_propagation()
print("✅ 服务时间、局部尾部与有限队列测试通过")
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
VALID_IO_OBJECTS = {"input", "artifact", "state", "output"}

def io_service_time_ms(num_bytes: int, bandwidth_gbps: float, fixed_latency_ms: float = 0.0) -> float:
    """Compute the ideal service time of one I/O operation."""
    if not isinstance(num_bytes, int) or isinstance(num_bytes, bool) or num_bytes < 0:
        raise ValueError("字节量必须为非负整数")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
           for x in (bandwidth_gbps, fixed_latency_ms)) or bandwidth_gbps <= 0 or fixed_latency_ms < 0:
        raise ValueError("字节、带宽或固定延迟非法")
    # TODO 1: Compute the I/O service time.
    transfer_ms = num_bytes / (bandwidth_gbps * 1_000_000_000) * 1000
    service_ms = transfer_ms + fixed_latency_ms
    return service_ms


def exposed_io_time_ms(service_ms: float, overlap_window_ms: float, *, blocking_dependency: bool) -> float:
    """Compute the time one I/O operation exposes on the critical path."""
    if type(blocking_dependency) is not bool:
        raise ValueError("依赖开关必须为布尔值")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x < 0
           for x in (service_ms, overlap_window_ms)):
        raise ValueError("时间不能为负数")
    # TODO 2: Compute the exposed I/O.
    hidden_ms = 0.0 if blocking_dependency else min(service_ms, overlap_window_ms)
    exposed_ms = service_ms - hidden_ms
    return exposed_ms


def io_critical_path_ledger(events: list[dict]) -> dict:
    """Accumulate event traffic and local tails; do not reconstruct the global critical path."""
    by_object = defaultdict(lambda: {"bytes": 0, "service_ms": 0.0, "exposed_ms": 0.0})
    for event in events:
        object_type = event["object"]
        frequency = event.get("frequency", 1)
        if object_type not in VALID_IO_OBJECTS or not isinstance(frequency, int) or isinstance(frequency, bool) or frequency <= 0:
            raise ValueError("I/O 对象或频率非法")
        service_ms = io_service_time_ms(
            event["bytes"], event["bandwidth_gbps"], event.get("fixed_latency_ms", 0.0)
        )
        exposed_ms = exposed_io_time_ms(
            service_ms, event.get("overlap_window_ms", 0.0),
            blocking_dependency=event.get("blocking_dependency", True),
        )
        by_object[object_type]["bytes"] += event["bytes"] * frequency
        by_object[object_type]["service_ms"] += service_ms * frequency
        by_object[object_type]["exposed_ms"] += exposed_ms * frequency
    return {
        "by_object": dict(by_object),
        "total_bytes": sum(item["bytes"] for item in by_object.values()),
        "total_service_ms": sum(item["service_ms"] for item in by_object.values()),
        "total_exposed_ms": sum(item["exposed_ms"] for item in by_object.values()),
    }


def simulate_output_backpressure(
    produce_intervals_ms: list[float], service_times_ms: list[float], queue_capacity: int,
) -> list[dict[str, float]]:
    """Simulate a single write-back channel; capacity includes the object being served, and backpressure delays subsequent production."""
    if not isinstance(queue_capacity, int) or isinstance(queue_capacity, bool) or queue_capacity <= 0:
        raise ValueError("queue_capacity 必须为正整数")
    if not produce_intervals_ms or len(produce_intervals_ms) != len(service_times_ms):
        raise ValueError("生产间隔与服务时间必须为等长非空序列")
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or value < 0
           for values in (produce_intervals_ms, service_times_ms) for value in values):
        raise ValueError("时间不能为负数")
    producer_clock = 0.0
    departures: list[float] = []
    records = []
    for interval_ms, service_ms in zip(produce_intervals_ms, service_times_ms):
        ready_ms = producer_clock + interval_ms
        departures = [value for value in departures if value > ready_ms]
        # TODO 3: Advance the finite queue.
        admitted_ms = min(departures) if len(departures) >= queue_capacity else ready_ms
        queue_wait_ms = max(0.0, admitted_ms - ready_ms)
        service_start_ms = max([admitted_ms, *departures])
        departures = [value for value in departures if value > admitted_ms]
        service_end_ms = service_start_ms + service_ms
        departures.append(service_end_ms)
        producer_clock = admitted_ms
        records.append({
            "ready_ms": ready_ms, "admitted_ms": admitted_ms, "queue_wait_ms": queue_wait_ms,
            "service_start_ms": service_start_ms, "service_end_ms": service_end_ms,
        })
    return records
```

### Analysis

#### TODO 1: Compute the service time

- Divide bytes by decimal GB/s, then convert seconds to milliseconds; fixed overhead may exist even for a zero-byte operation.
- The reference implementation adds transfer and fixed overhead; the known unit conversion and zero-byte tests check the computation, and the invalid-value tests reject infinite values and inputs with the wrong unit type.

#### TODO 2: Compute the local exposed tail

- A blocking dependency does not use an independent window; when overlap is possible, at most the smaller of the service time and the window is hidden.
- The reference implementation returns the unhidden tail; the tests cover windows smaller than, equal to, and larger than the service time, preventing negative waiting or a hidden amount larger than the service amount.

#### TODO 3: Advance the finite queue

- Capacity counts the object being served; when capacity is full, it waits for the earliest completion, and the single-channel service must also wait for all preceding services to finish.
- The reference implementation advances the producer clock with the enqueue time; the capacity-comparison test checks burst buffering, the exact time-series test confirms that backpressure really delays subsequent production, and no further waiting is needed when the boundary is equal.
<a id="gpu-experiment"></a>

## Step 5: GPU mechanism experiment — segmented I/O versus the copy–compute pipeline

The CPU problems estimate single service, local tails, and the finite queue; the GPU experiment separately measures local save, warm-cache load, bidirectional movement, and write-back, then compares the serial and double-buffered computation paths with the same input. Segmented measurement and pipeline comparison are two sets of experiments, and the latter does not include all the file read/write stages of the former.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether double-buffer orchestration shortens the completion time of local copy + computation | Deterministic models of local service, window, and backpressure | Segmented service amounts and the full device pipeline time; this page does not measure remote state transfer, collective communication, or a finite output queue |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses `PERF-CUDA-MECHANISM`; on the first run, create and pre-check the environment according to the [topic Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart), and see the [experiment asset table](../topic_discussion/performance_optimization/experiment_assets.md) for the input and results. Tensors are synthesized locally, with no model or data download.

| Configuration layer | Fixed setting in this section | Modification rule |
| --- | --- | --- |
| Local artifact | 64 MiB FP32 tensor, on the file system where the result directory resides | Save does not request `fsync`; load is affected by the page cache and is not interpreted as persistent-media speed or cold start |
| Segmented timing | Save, warm load, pageable/pinned H2D, D2H + save | Wall clock and CUDA event scopes differ, and the items are not added into one end-to-end time |
| Pipeline comparison | 8 batches of the same data and the same matrix; serial versus independent copy stream + double buffering | Preserve the copy-completion and slot-computation-completion dependencies; the output compares only the cumulative checksum of the last round |
| Repetition method | 5 warmups, 20 alternating-order rounds | Save the per-run pipeline times; the segmented part has only summaries, without a timeline or overlap ratio |
| Decision threshold | Checksum passes, median speedup at least 1.05, P95 decreases | Means at least about a 4.76% time reduction, not written interchangeably as a 5% time reduction |
| Check version | Current v3 adds input-file and output-file reload comparison; the timing protocol follows v2 | The current historical result is v2, whose file-reload check is not yet complete; the v3 real check has not been run |
| Results and temporary artifacts | JSON and a `runtime_<run_label>` directory with the same label | Do not overwrite existing results or directories; commit the JSON, and temporary tensors are not evidence attachments |

```python
RUN_MODE = "dry_run"  # Default dry_run; change to real_gpu to execute the real I/O matrix.
RUN_LABEL = "default"  # Default default; change to a unique label for a formal re-measurement.
PROFILE_ID = "PERF-CUDA-MECHANISM"  # Default performance mechanism environment.
SEMANTIC_ID = "PERF-IO"  # Stable mechanism ID.
WORKLOAD_VERSION = "v3"  # v3 adds file-reload content verification; stage timing and pipeline protocol follow v2.
GPU_CONFIG = {
    "tensor_mib": 64,          # Default 64 MiB; controls the artifact, movement, and pipeline total bytes.
    "pipeline_batches": 8,     # Default 8; splits the total tensor into equally sized pipeline batches.
    "hidden_size": 1024,       # Default 1024; fixes the feature dimension of the per-batch matrix computation.
    "minimum_speedup": 1.05,   # Default 1.05; minimum median speedup required to adopt the overlap candidate.
    "warmup": 5,               # Default 5; used to warm up the file system, CUDA, and the overlap path.
    "repeats": 20,             # Default 20; statistics for median and P95, with the run order alternating each round.
    "seed": 42,                # Default 42; fixes tensors and weights.
}
RESULTS_RELATIVE_DIR = "benchmarks/results/perf_io_critical_path"
```

### 5.2 Execute and save JSON

Execute after the environment pre-check passes. The two pipelines use the same buffer size; the copy stream must wait for the slot's previous computation to finish, and the compute stream must wait for this batch's copy to finish. The added file-content check is outside the timing interval, and the default `dry_run` neither reads nor writes temporary tensors and does not import a CUDA framework.

```python
from pathlib import Path
import json
import math
import platform
import statistics
import subprocess
import sys
import time

if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("RUN_MODE 只能为 dry_run 或 real_gpu")
for key in ("tensor_mib", "pipeline_batches", "hidden_size", "warmup", "repeats"):
    value = GPU_CONFIG[key]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{key} 必须为正整数")
if not isinstance(GPU_CONFIG["minimum_speedup"], (int, float)) or isinstance(GPU_CONFIG["minimum_speedup"], bool) or not math.isfinite(GPU_CONFIG["minimum_speedup"]) or GPU_CONFIG["minimum_speedup"] < 1:
    raise ValueError("最低加速比必须有限且不小于 1")

if RUN_MODE == "real_gpu":
    import torch
    from tools.project_runtime import resolve_project_root, save_json_record_once

    if not RUN_LABEL or RUN_LABEL == "default" or Path(RUN_LABEL).name != RUN_LABEL:
        raise ValueError("正式运行需要不含目录分隔符的唯一 RUN_LABEL")
    REPO_ROOT = resolve_project_root()
    RESULTS_DIR = REPO_ROOT / RESULTS_RELATIVE_DIR
    RUNTIME_DIR = RESULTS_DIR / f"runtime_{RUN_LABEL}"
    result_path = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    if result_path.exists() or RUNTIME_DIR.exists():
        raise FileExistsError("同标签结果或运行目录已存在，请读取记录或更换 RUN_LABEL")
    subprocess.run([sys.executable, str(REPO_ROOT / "tools/environment_preflight.py"),
                    "--profile", PROFILE_ID], check=True)

    def _p95(values):
        values = sorted(values)
        return values[int(0.95 * (len(values) - 1))]
    
    def _summary(values):
        return {"median_ms": statistics.median(values), "p95_ms": _p95(values)}
    
    def _wall_ms(fn):
        start = time.perf_counter()
        value = fn()
        return value, (time.perf_counter() - start) * 1000
    
    def _cuda_copy_ms(source, non_blocking):
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        target = source.to("cuda", non_blocking=non_blocking)
        end.record()
        torch.cuda.synchronize()
        return target, begin.elapsed_time(end)
    
    def _serial_pipeline_ms(host_batches, weight, device_buffers, output_buffers):
        """Execute H2D and matrix computation sequentially on the default Stream."""
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        checksum = torch.zeros((), device="cuda")
        begin.record()
        for index, host_batch in enumerate(host_batches):
            slot = index % 2
            device_buffers[slot].copy_(host_batch, non_blocking=True)
            torch.mm(device_buffers[slot], weight, out=output_buffers[slot])
            checksum = checksum + output_buffers[slot].sum()
        end.record()
        end.synchronize()
        return float(begin.elapsed_time(end)), float(checksum.item())
    
    def _overlapped_pipeline_ms(host_batches, weight, device_buffers, output_buffers):
        """Use a copy Stream and double buffering to overlap the next batch's H2D with the current batch's computation."""
        compute_stream = torch.cuda.current_stream()
        copy_stream = torch.cuda.Stream()
        copy_done = [torch.cuda.Event() for _ in range(2)]
        compute_done = [torch.cuda.Event() for _ in range(2)]
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        checksum = torch.zeros((), device="cuda")
        begin.record(compute_stream)
        copy_stream.wait_event(begin)
        for index, host_batch in enumerate(host_batches):
            slot = index % 2
            with torch.cuda.stream(copy_stream):
                if index >= 2:
                    copy_stream.wait_event(compute_done[slot])
                device_buffers[slot].copy_(host_batch, non_blocking=True)
                copy_done[slot].record(copy_stream)
            compute_stream.wait_event(copy_done[slot])
            with torch.cuda.stream(compute_stream):
                torch.mm(device_buffers[slot], weight, out=output_buffers[slot])
                checksum = checksum + output_buffers[slot].sum()
                compute_done[slot].record(compute_stream)
        end.record(compute_stream)
        end.synchronize()
        return float(begin.elapsed_time(end)), float(checksum.item())
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU；无 GPU 时保持 RUN_MODE="dry_run"。')
    torch.manual_seed(GPU_CONFIG["seed"])
    elements = GPU_CONFIG["tensor_mib"] * 2**20 // 4
    source = torch.randn(elements, dtype=torch.float32)
    pinned = source.pin_memory()
    batch_count = GPU_CONFIG["pipeline_batches"]
    hidden_size = GPU_CONFIG["hidden_size"]
    if elements % (batch_count * hidden_size) != 0:
        raise ValueError("tensor_mib 必须能被 pipeline_batches × hidden_size 整除")
    rows_per_batch = elements // (batch_count * hidden_size)
    host_batches = list(pinned.view(batch_count, rows_per_batch, hidden_size).unbind(0))
    weight = torch.randn(hidden_size, hidden_size, device="cuda")
    device_buffers = [torch.empty_like(host_batches[0], device="cuda") for _ in range(2)]
    output_buffers = [torch.empty(rows_per_batch, hidden_size, device="cuda") for _ in range(2)]
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path, output_path = RUNTIME_DIR / "artifact.pt", RUNTIME_DIR / "output.pt"
    torch.save(source, artifact_path)

    save_ms, load_ms, pageable_h2d_ms, pinned_h2d_ms, writeback_ms = [], [], [], [], []
    total = GPU_CONFIG["warmup"] + GPU_CONFIG["repeats"]
    for index in range(total):
        _, save_t = _wall_ms(lambda: torch.save(source, artifact_path))
        loaded, load_t = _wall_ms(lambda: torch.load(artifact_path, map_location="cpu", weights_only=True))
        device_pageable, pageable_t = _cuda_copy_ms(loaded, False)
        device_pinned, pinned_t = _cuda_copy_ms(pinned, True)
        def writeback():
            host = device_pinned.to("cpu")
            torch.save(host, output_path)
            return host
        host_output, output_t = _wall_ms(writeback)
        if index >= GPU_CONFIG["warmup"]:
            save_ms.append(save_t); load_ms.append(load_t)
            pageable_h2d_ms.append(pageable_t); pinned_h2d_ms.append(pinned_t)
            writeback_ms.append(output_t)

    for _ in range(GPU_CONFIG["warmup"]):
        _serial_pipeline_ms(host_batches, weight, device_buffers, output_buffers)
        _overlapped_pipeline_ms(host_batches, weight, device_buffers, output_buffers)
    serial_samples, overlap_samples = [], []
    serial_checksum = overlap_checksum = None
    for repeat in range(GPU_CONFIG["repeats"]):
        order = ("serial", "overlap") if repeat % 2 == 0 else ("overlap", "serial")
        for path in order:
            if path == "serial":
                elapsed_ms, serial_checksum = _serial_pipeline_ms(host_batches, weight, device_buffers, output_buffers)
                serial_samples.append(elapsed_ms)
            else:
                elapsed_ms, overlap_checksum = _overlapped_pipeline_ms(host_batches, weight, device_buffers, output_buffers)
                overlap_samples.append(elapsed_ms)

    artifact_load_correct = bool(torch.equal(source, loaded))
    output_reload_correct = bool(torch.equal(source, torch.load(output_path, map_location="cpu", weights_only=True)))
    artifact_correct = artifact_load_correct and output_reload_correct and bool(torch.equal(source, host_output))
    pipeline_relative_diff = abs(serial_checksum - overlap_checksum) / max(abs(serial_checksum), 1e-12)
    pipeline_correct = pipeline_relative_diff <= 1e-5
    phase_metrics = {
        "artifact_save": _summary(save_ms), "artifact_load_warm_cache": _summary(load_ms),
        "pageable_h2d": _summary(pageable_h2d_ms), "pinned_non_blocking_h2d": _summary(pinned_h2d_ms),
        "output_d2h_and_save": _summary(writeback_ms),
    }
    serial_summary, overlap_summary = _summary(serial_samples), _summary(overlap_samples)
    pipeline_metrics = {
        "serial_copy_then_compute": serial_summary,
        "double_buffer_overlap": overlap_summary,
        "median_speedup": serial_summary["median_ms"] / overlap_summary["median_ms"],
        "median_exposed_reduction_ms": serial_summary["median_ms"] - overlap_summary["median_ms"],
        "p95_reduction_ms": serial_summary["p95_ms"] - overlap_summary["p95_ms"],
        "serial_samples_ms": serial_samples, "overlap_samples_ms": overlap_samples,
    }
    if not artifact_correct or not pipeline_correct:
        decision = "reject_correctness_failure"
    elif (pipeline_metrics["median_speedup"] >= GPU_CONFIG["minimum_speedup"] and
          overlap_summary["p95_ms"] < serial_summary["p95_ms"]):
        decision = "accept_overlap_for_local_pipeline"
    elif overlap_summary["median_ms"] < serial_summary["median_ms"]:
        decision = "tune_overlap_small_gain"
    else:
        decision = "keep_serial_path"
    record = {
        "schema_version": "performance-io-mechanism/v3", "profile_id": PROFILE_ID,
        "semantic_id": SEMANTIC_ID, "run_label": RUN_LABEL,
        "framework": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda},
        "hardware": {"device": torch.cuda.get_device_name(0),
                     "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "storage": {"runtime_dir": str(RUNTIME_DIR), "cache_scope": "local_warm_cache"},
        "workload": {**GPU_CONFIG, "version": WORKLOAD_VERSION, "rows_per_batch": rows_per_batch},
        "metrics": {"phase_service_times": phase_metrics, "pipeline_critical_path": pipeline_metrics},
        "correctness": {"artifact_roundtrip_passed": artifact_correct,
                        "artifact_load_passed": artifact_load_correct,
                        "output_reload_passed": output_reload_correct,
                        "pipeline_checksum_relative_diff": pipeline_relative_diff,
                        "pipeline_passed": pipeline_correct},
        "failure": None, "evidence_level": "local_mechanism_benchmark", "decision": decision,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json_record_once(result_path, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))
else:
    print({"run_mode": RUN_MODE, "profile_id": PROFILE_ID, "semantic_id": SEMANTIC_ID, "config": GPU_CONFIG})
```

### 5.3 Read the results

Fill in an existing `RUN_LABEL` and read independently. First check the version, file-check scope, and cache conditions, then read the segmented summaries and all pipeline samples; the field name `median_exposed_reduction_ms` is a historical name, and the actual computation is the difference between the medians of the two paths, not a directly measured exposed I/O duration.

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
        "schema_version", "run_label", "framework", "hardware", "workload", "storage",
        "correctness", "failure", "evidence_level", "decision",
    )}, ensure_ascii=False, indent=2))
    if record.get("workload", {}).get("version") == "v2":
        print("历史 v2 未核对文件重新加载后的内容；往返字段不能证明完整文件往返一致。")
    print("阶段 | 中位数 ms | P95 ms")
    for name, metrics in record["metrics"]["phase_service_times"].items():
        print(name, metrics["median_ms"], metrics["p95_ms"])
    pipeline = record["metrics"]["pipeline_critical_path"]
    print("流水线汇总：", {key: value for key, value in pipeline.items() if not key.endswith("_samples_ms")})
    print("轮次 | 串行 ms | 双缓冲 ms")
    for index, (serial, overlap) in enumerate(zip(pipeline["serial_samples_ms"],
                                                pipeline["overlap_samples_ms"]), 1):
        print(index, serial, overlap)
```

### 5.4 Interpret the results and make a decision

The current registration is [rtx5070ti_io_v2](../../benchmarks/results/perf_io_critical_path/perf-io_rtx5070ti_io_v2.json), with workload version v2. All 20 rounds of the double-buffered device pipeline are faster than the corresponding serial path, with a median speedup of about 1.42; this result supports a net benefit for the local copy + computation path, but does not directly record the movement overlap ratio or cross-run stability.

The historical v2 artifact fields compare only the source tensor with the tensor transferred back from the pinned device copy, without checking the reloaded content of the loaded file and output file; the pipeline checks only the cumulative checksum of the last round. The original adoption state is retained; complete file round-trip and element-wise pipeline correctness still need supplementary verification, and the historical fields must not be interpreted more broadly.

| Observation item | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Storage condition | `storage.cache_scope` | Local warm cache, 64 MiB FP32 | Do not extrapolate to cold cache, remote storage, or persisted on-disk time |
| Check scope | `correctness` | Tensor host–device–host comparison passes; pipeline checksum difference is 0 | Not yet a full file round-trip or element-wise pipeline output check; v3 adds file checks |
| Segmented service | Save / load / pageable H2D / pinned H2D / D2H + save | Median about 39.75 / 14.40 / 6.44 / 4.68 / 49.08 ms | Do not add independent measurements, and do not substitute a local movement speedup for total pipeline time |
| Device pipeline | Times of the two paths and per-round samples | Median 7.07 → 4.96 ms, P95 7.15 → 5.07 ms; 20/20 rounds faster | Net time drops by about 29.7%; the whole difference cannot be attributed to reduced exposed movement |
| Historical decision | `median_speedup` and `decision` | 1.42×, original `accept_overlap_for_local_pipeline` | The performance condition is met; keep the local result and complete correctness before using it for a larger workload |
## Related Reading

When H2D, asynchronous execution, or checkpoint read/write needs to be measured, these pages and official notes can be consulted.

- [Performance Optimization · 05 Computation, Communication, and I/O](../topic_discussion/performance_optimization/05_compute_communication_and_io.md)
- [Part 01 · 17 CUDA Stream and Asynchrony](../01_Hardware_Math_and_Systems/17_CUDA_Stream_and_Asynchrony.md)
- [PyTorch CUDA semantics](https://pytorch.org/docs/stable/notes/cuda.html)
- [PyTorch serialization semantics](https://pytorch.org/docs/stable/notes/serialization.html)
