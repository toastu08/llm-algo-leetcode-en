# 06. Communication Profiling and Overlap

## Learning Questions

Total communication duration is not the same as the communication time that actually slows down the critical path. Communication profiling must put collective communication back onto the computation timeline, distinguish the portion already covered by computation from the portion exposed on the step or request critical path, and only then decide whether to reduce payload, lower frequency, or adjust scheduling.

![From total communication time to exposed communication time](../../docs/public/topic_discussion/communication_parallelism/communication_overlap_timeline.svg)

## Core Mechanics

### Explaining Communication Cost with Four Quantities

| Quantity | Question it answers | Common sources |
|:---|:---|:---|
| collective communication | what coordination semantics are used | All-Reduce, Gather, Scatter, All-to-All, P2P |
| payload | how many bytes are exchanged each time | gradient buckets, activations, KV, token dispatch |
| call frequency | how many times a step / request triggers it | bucket count, layer count, micro-batch, routing rounds |
| communication–computation overlap | how much communication runs in parallel with useful computation | stream, bucket ready time, double buffering and scheduling |

### Comparing Communication and Overlap on the Same Time Basis

The time of one collective communication can first be approximated by launch latency plus payload transfer: $T_{comm} \approx \alpha + \beta \cdot bytes$. Multiple calls must also be multiplied by frequency, but these times cannot all be added directly to step time. What actually affects end-to-end time is the interval not covered by independent computation.

Let `step_time_ms` be the full step time of the slowest rank, `comm_total_ms` the sum of communication kernel intervals, and `exposed_comm_ms` the communication interval that falls on the critical path and is not covered by useful computation; then the exposed communication ratio is:

$$
\text{comm\_exposed\_ratio} = \frac{\text{exposed\_comm\_ms}}{\text{step\_time\_ms}}
$$

| Field | How it is computed or read | Question it can answer | Evidence it cannot replace |
|:---|:---|:---|:---|
| `median_max_rank_ms` | take max-rank per run first, then the median across repetitions | the typical critical path of a synchronized step | P95 long tail and raw per-rank values |
| `p95_max_rank_ms` | take the P95 of the max-rank times from repeated runs | jitter and tail degradation | average effective bandwidth |
| `comm_total_ms` | merge the total duration of NCCL intervals on the same rank | the total volume of communication work | the time exposed on the critical path |
| `exposed_comm_ms` | compute the uncovered portion from trace dependencies and time intervals | how much step time communication actually extends | the savings of a synthetic serial/overlap microbenchmark |
| `comm_exposed_ratio` | `exposed_comm_ms / step_time_ms` | whether the communication critical path should be optimized first | scaling efficiency across topologies |

### Locating Exposed Communication from the Trace

First determine the dependencies in the trace, then compare the slowest-rank time. Simply adding up all NCCL kernels double-counts the portion already overlapped with computation, and also fails to explain why a particular hotspot rank slows down the global synchronization.

| Trace symptom | Possible cause | Next verification |
|:---|:---|:---|
| many short collectives | buckets too fragmented, launch cost dominates | merge buckets, compare call count and total time |
| a single long collective | large payload or insufficient link bandwidth | payload sweep, topology and effective bandwidth |
| communication and computation are serial | dependencies too tight, stream or scheduling not overlapped | check ready time, stream, and execution order |
| large time differences between ranks | uneven workload, routing, or stage | compare per-rank load and max-rank time |
| total communication is high but the step did not slow down | most communication is already covered | record exposed communication rather than total duration only |

## Selection Conditions and Verification Evidence

| Purpose | Entry |
|:---|:---|
| Build intuition for asynchronous execution | [Part 01 · 17 CUDA Stream](../../01_Hardware_Math_and_Systems/17_CUDA_Stream_and_Asynchrony.ipynb) |
| Learn communication scheduling | [Part 01 · 27 Communication Scheduling Optimization](../../01_Hardware_Math_and_Systems/27_Communication_Scheduling_Optimization.ipynb) |
| Measure the collective communication matrix | [Part 02 · 47 NCCL Communication Profiling](../../02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb) |
| Form a mitigation strategy from the trace | [Part 02 · 48 Communication Hotspots](../../02_PyTorch_Algorithms/48_Communication_Hotspots_and_Mitigation.ipynb) |

## Related Reading

- [PyTorch Profiler](https://pytorch.org/docs/stable/profiler.html)
- [NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/)
