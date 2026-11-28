# 05 Bottleneck Attribution: Compute, Bandwidth, Capacity, Communication, I/O, and Queuing

The timeline shows who is waiting for whom, and the residency records show which objects exist together at the peak. Combining the amount of computation, the bytes moved, and resource references, you can propose a cause in terms of compute, bandwidth, capacity, or waiting, and then design a set of comparisons to check that explanation.

## Proposing Possible Causes from Observations

From the timeline, residency records, or resource measurements already obtained, choose the one cause most likely to limit the target metric, write down the observations that support it, and the next comparison that can distinguish causes. Multiple limits may exist at the same time; continue checking according to the comparison results afterwards.

| Possible cause | Common phenomenon | Next check | Where it is easy to misjudge |
|:---|:---|:---|:---|
| Compute | Core operators consistently occupy the critical path | FLOPs, Tensor Core paths, compute-kernel time and call count | Taking a high operator time share as a reason the compute kernel must be rewritten |
| Bandwidth | Latency grows approximately linearly as data volume increases | Bytes moved, bandwidth utilization, arithmetic intensity, and cache hits | Taking low GPU utilization as limited memory bandwidth |
| Capacity | OOM, concurrency drops, or frequent eviction | Active objects, peak residency, fragmentation, and reclamation events | Taking the allocator's retained amount as the amount of effective state |
| Communication | Collective communication or synchronization is exposed on the critical path | Payload, frequency, per-process time, topology, and overlap window | Attributing poor multi-GPU scaling only to network bandwidth |
| I/O | The GPU waits for input, artifact, or state transfer | Stage times for reads/parsing/H2D/write-back and queue depth | Taking slow file reads as the end-to-end main bottleneck |
| Queuing | TTFT/P99 rises while a single computation stays stable | Arrival traces, queuing wait, admission, and batch state | Assuming a larger batch size always improves serving efficiency |

<a id="用算术强度比较计算与带宽约束"></a>

## Comparing Compute and Bandwidth Constraints with Arithmetic Intensity

First select one operator and one storage level, then put the amount of computation and the traffic at that level into the same model. Let $F$ be the number of floating-point operations, $B>0$ the bytes read and written at that level, $P_{\max}$ the upper bound on compute throughput for the matching precision and compute path, and $W_{\max}$ the upper bound on bandwidth at that level; then the ideal Roofline model is:

$$
I=\frac{F}{B},\qquad P\le\min(P_{\max},I W_{\max}),\qquad
T\ge\max\left(\frac{F}{P_{\max}},\frac{B}{W_{\max}}\right).
$$

$I$ is the arithmetic intensity in FLOP/byte; $P$ is in FLOP/s, $W_{\max}$ in byte/s, and $T$ in seconds. The larger of the two ideal durations gives the resource lower bound; launch, synchronization, queuing, and insufficient overlap further increase the duration. When $B$ is estimated from the minimum traffic, the cache-reuse assumptions should be stated, and it should not be treated as the actual traffic measured by hardware counters.

An empirical microbenchmark gives a reference throughput and a reference bandwidth, not strict hardware upper bounds. When substituting them into the model for comparison, mark them as an "empirical reference"; measurements at other shapes or execution paths may be slightly above the reference values. The ratio of an operator to the reference value only supports local analysis; whether it limits the end-to-end time is still decided by the critical-path comparison.

<a id="通信何时延长完成时间"></a>

## When Communication Extends Completion Time

When multi-GPU throughput does not grow with the number of GPUs, collective communication, synchronization, data movement, and computation should be placed on the same timeline. The communication duration is only the raw cost; only the part that is not hidden by computation and enters the critical path constitutes an exposed communication bottleneck.

For an already-ready communication task, if it can start at the same time as subsequent independent computation, and both must finish before the next consumption point, then $T_{\mathrm{wait}}=\max(0,T_{\mathrm{comm}}-T_{\mathrm{ind}})$ can express the extra wait at that consumption point. $T_{\mathrm{comm}}$ is the communication duration, $T_{\mathrm{ind}}$ is the independent-computation window, and all three use the same time unit. Delayed initiation, resource contention, or more complex dependencies must be taken back to the actual timeline and cannot be directly plugged into this simplified formula.

| Observation | Possible cause | Comparison method |
|:---|:---|:---|
| Collective communication duration rises | Change in payload, topology, or call frequency | Fix the model and global batch, and align message bytes with collective communication counts |
| Gaps appear before and after computation | Synchronization, dependencies, or initiation timing | Inspect CUDA streams, event dependencies, and per-process timelines |
| The overlap window shrinks | Insufficient overlappable computation or changed scheduling order | Compare communication time, overlappable window, and exposed time |
| The tail process keeps lagging | Uneven data, routing, or hardware load | Record per-process stage time and payload distribution |

![Communication wait and computation overlap](../../docs/public/topic_discussion/performance_analysis/communication_overlap_map.svg)

## From Attribution to Discriminating Experiments

The compute and bandwidth comparison uses [Part 02 · PERF-ROOFLINE](../../02_PyTorch_Algorithms/PERF-ROOFLINE_Arithmetic_Intensity_and_Resource_Ceiling.ipynb) to record the workload and empirical reference; for the principles, see [Part 01 · 02 Parameters and FLOPs](../../01_Hardware_Math_and_Systems/02_LLM_Params_and_FLOPs.ipynb), [Part 01 · 03 GPU Architecture and Memory](../../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.ipynb), and [Part 01 · 13 Bottleneck Localization](../../01_Hardware_Math_and_Systems/13_Profiling_and_Bottleneck_Analysis.ipynb). For the communication comparison, check the payload and topology starting from [Part 01 · 05 Communication Topologies](../../01_Hardware_Math_and_Systems/05_Communication_Topologies.ipynb) and [Part 01 · 20 NCCL and AllReduce](../../01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.ipynb), then collect real traces with [Part 02 · 47 NCCL Communication Profiling](../../02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb).

When the comparison result supports the current explanation, attach the measurement scope, raw results, and unexplained phenomena in the [diagnosis record](./07_diagnosis_and_action_decision.md), then move into [Performance Optimization](../performance_optimization/intro.md) to compare concrete options; when the result does not match expectations, record the excluded causes and check the next item.
