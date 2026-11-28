# 03 Timeline, I/O, and Critical Path

The same "slow" can come from the amount of computation, compute-kernel launches, input transfer, synchronization waits, or request queuing. Establish a baseline first, then use a stage timeline to decide which segment has entered the critical path.

<a id="建立可比较的时间基线"></a>

## Building a Comparable Time Baseline

Reuse the fixed conditions of the baseline; first determine which stages this timing covers, then choose the metrics. For the share of each training stage, use timings from the same run and the same scope: a separately measured total forward time cannot serve as the denominator for a whole training step; when using the sum of non-overlapping stages or the end-to-end time, also state which one it is.

| Scenario | Preferred metrics | Stages to separate |
|:---|:---|:---|
| Training | Training-step time (`step_time_ms`), samples/second | Data reads, host-to-device transfer (H2D), forward pass, backward pass, optimizer update |
| Single-request inference | `TTFT`, `TPOT`, end-to-end latency | Input processing, prefill, decode, streaming output |
| Batching / serving | Throughput, P50 / P99, queuing wait | Queuing, batch formation, execution, network and output |

## Locating Time and Waits from the Execution Trace

First map framework operators to device compute kernels, then inspect waits together with host submission, synchronization, and input events. A high cumulative operator time may come from frequent calls or from one long kernel; for device gaps, trace back to the dependencies that are not yet satisfied.

| Object of observation | Possible meaning | Evidence still needed |
|:---|:---|:---|
| High operator call count | The graph is split too finely, or Python dispatch is frequent | Number of compute kernels, launch gaps |
| High compute-kernel duration | Compute or memory access may be the hotspot | Shapes, utilization, memory-access metrics |
| H2D or data reads lengthen | The input pipeline may extend completion time | Data loader, prefetching, storage, and batch shape |
| CPU/GPU gaps | Synchronization, waiting, or blocked dependencies | CUDA streams, queues, and upstream events |

![Time, input transfer, and the critical path](../../docs/public/topic_discussion/performance_analysis/time_breakdown_trace.svg)

<a id="同一时间窗口怎样汇总"></a>

## How to Aggregate over the Same Time Window

Throughput must state the unit of work and the measurement window. Let $N$ be the number of samples, requests, or tokens completed in the window, and $T>0$ the total seconds including the relevant waits; then throughput is $Q=N/T$. Report failures and unfinished items separately; output-token throughput and request throughput cannot be used interchangeably.

When comparing a baseline duration $T_b>0$ with a candidate duration $T_c>0$ over the same scope, the speedup is $S=T_b/T_c$ and the latency reduction is $d=1-T_c/T_b$. For example, going from 10 ms to 8 ms is a $1.25\times$ speedup and a 20% latency reduction; the increase in speedup and the latency reduction have different denominators. Repeated experiments should also state whether the comparison here uses the mean, the median, or a paired statistic.

The durations of overlapping events cannot be added directly into the end-to-end duration. Let the $i$-th event occupy the half-open interval $I_i=[s_i,e_i)$, where $s_i,e_i$ are the start and end instants on the same time axis; then the time covered by these events is:

$$
T_{\mathrm{busy}}=\left|\bigcup_i I_i\right|\le\sum_i(e_i-s_i).
$$

Here $|\cdot|$ denotes the total length of the union of intervals, in the same unit as the timestamps; $T_{\mathrm{busy}}$ does not include the gaps between intervals, nor does it automatically equal the duration of the whole request or training step. Nested host annotations and device events should be analyzed in layers to avoid double counting.

To explain completion time, data dependencies and the execution order on the same resource must also be included. Let the events form an acyclic graph, let $d_i$ be the duration of event $i$, and let $\mathcal P$ be the set of dependency paths from start to end; then the lower bound on completion time given by the dependencies is:

$$
T_{\mathrm{dep}}=\max_{p\in\mathcal P}\sum_{i\in p}d_i,\qquad T_{\mathrm{obs}}\ge T_{\mathrm{dep}}.
$$

$p$ denotes one path, and $T_{\mathrm{obs}}$ is the actual duration within the same measurement window. When waits, launch latency, or resource-serialization constraints are not recorded, this lower bound is loose; only when the relevant constraints and durations are expressed completely can the longest path reconstruct the completion time. In the figure, A waits for input and host submission, while B depends both on A's result and on its own host submission; in this example A finishes first, the device keeps waiting for B's submission, and the host consumes the result after B completes.

## Choosing the Tool Layer by Analysis Goal

Start with lightweight timing to confirm the phenomenon, then use framework tracing to locate the stage. When cross-thread waits, the efficiency of a single compute kernel, or multi-process communication must be explained, choose the corresponding tool and keep the same workload and collection scope.

| Analysis goal | Preferred tool and evidence | Condition for escalation | Tool after escalation |
|:---|:---|:---|:---|
| Confirm whether total time, stage time, or peak has changed | Repeated samples from `perf_counter`, CUDA event timing, and memory APIs | Aggregate metrics cannot explain where the time went | PyTorch Profiler |
| Locate operators, input transfer, and CPU/GPU gaps | Events, shapes, and execution traces from PyTorch Profiler | Cross-thread behavior, CUDA streams, synchronization, or system I/O must be explained | Nsight Systems |
| Explain the efficiency of a single compute kernel | Framework tracing confirms that this compute kernel is on the critical path | Memory throughput, occupancy, and instruction-level evidence are needed | Nsight Compute |
| Explain the memory peak | PyTorch memory statistics, memory snapshots, and the object residency timeline | Object identity, allocation stack, or peak overlap cannot be confirmed | Joint analysis of memory snapshots and call stacks |
| Explain multi-GPU scaling loss | Per-process stage time, payload, and collective communication records | The slowest process, topology, load imbalance, and exposed communication must be separated | NCCL execution traces, HTA, or Nsight Systems |
| Explain inference-serving tail latency | TTFT, TPOT, queue and request execution traces | Caches, batches, scheduling, and backend execution must be correlated | Request tracing and system timeline of the serving backend |

## Keeping Reviewable Tool Artifacts

Each tool saves raw artifacts traceable to this run together with accompanying context, for later re-inspection; see the [experiment assets table](./experiment_assets.md) for fields and registration locations.

| Tool layer | Raw artifacts to save | Context recorded at the same time |
|:---|:---|:---|
| Lightweight measurement | Every timing, peak, and failed sample | Units, synchronization method, warmup, and repeat count |
| PyTorch Profiler | Execution trace files and operator summary | Collection plan, activity types, and shape and call-stack switches |
| Memory analysis | Memory snapshot or object residency records | Peak stage, object identity, `allocated` / `reserved` |
| Nsight Systems | System trace report | Collection command, time window, processes and devices |
| Nsight Compute | Compute-kernel report | Compute-kernel name, input shapes, metric set, and call site |
| NCCL / multi-process tracing | Per-process execution traces and collective communication summary | Process count, topology, payload, slowest process, and clock synchronization method |
| Serving tracing | Request-level execution traces | Arrival time, input/output length, caches, batches, and scheduling state |


## Choosing the Comparison by Wait Source

For how events, resources, and preceding and following dependencies are recorded, see [Part 02 · PERF-TRACE Execution Traces and Critical Path](../../02_PyTorch_Algorithms/PERF-TRACE_Trace_Dependencies_and_Critical_Path.ipynb). To review the principles of transfer, launch, or synchronization, see [Part 01 · 07 Heterogeneous Scheduling](../../01_Hardware_Math_and_Systems/07_CPU_GPU_Heterogeneous_Scheduling.ipynb), [Part 01 · 15 CUDA Execution Model](../../01_Hardware_Math_and_Systems/15_CUDA_Execution_Model.ipynb), and [Part 01 · 17 CUDA Streams](../../01_Hardware_Math_and_Systems/17_CUDA_Stream_and_Asynchrony.ipynb) respectively. Use the table below to choose where to continue verification.

| Current observation | Next comparison or analysis |
|:---|:---|
| The device waits for the next batch of input | [Part 02 · PERF-INPUT](../../02_PyTorch_Algorithms/PERF-INPUT_Training_Input_Pipeline_Performance.ipynb) compares data preparation, prefetching, and transfer |
| Artifact reads, state transfer, or output write-back lengthen completion time | [Part 02 · PERF-IO](../../02_PyTorch_Algorithms/PERF-IO_Artifact_State_and_Output_IO_Critical_Path.ipynb) checks per-stage time and overlappable windows |
| Capacity and wait affect each other | Record the peak with [04 Memory Timeline](./04_memory_timeline_and_residency.md), then check the cause with [05 Bottleneck Attribution](./05_bottleneck_attribution.md) |
| Compute or synchronization has become the main suspect | Use [05 Bottleneck Attribution](./05_bottleneck_attribution.md) to choose a resource or dependency comparison |
